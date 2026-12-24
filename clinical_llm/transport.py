"""Single-turn chat. Inject a callable returning (HTTP status, response bytes).

A request without a body is a GET.
"""
from dataclasses import dataclass, field
from http.client import HTTPConnection, HTTPSConnection, HTTPException
from ipaddress import ip_address
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urlsplit


def unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def parse(raw):
    data = json.loads(raw, object_pairs_hook=unique)
    json.dumps(data, allow_nan=False, ensure_ascii=False).encode()
    return data


def leaves(data):
    """Give every key and every single value of parsed JSON as text."""
    if isinstance(data, dict):
        for key, value in data.items():
            yield key
            yield from leaves(value)
    elif isinstance(data, list):
        for value in data:
            yield from leaves(value)
    else:
        yield str(data)


MAX_RESPONSE = 1024 * 1024
LIST_SECONDS = 20
# Finish reasons of a complete answer. None: the endpoint does not report one.
COMPLETE = (None, "stop", "eos", "end_turn", "stop_sequence")
CUT_OFF = ("The model's answer was cut off. Raise the maximum output tokens "
           "(Admin page or RTSEG_LLM_MAX_OUTPUT_TOKENS) or the timeout.")


class AnswerError(ValueError):
    """The endpoint explicitly reported that it could not supply an answer."""


def endpoint(url):
    if "?" in url or "#" in url or any(ord(c) <= 32 or ord(c) == 127 for c in url):
        raise ValueError("Invalid endpoint")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None:
        raise ValueError("Invalid endpoint")
    if parts.port == 0:
        raise ValueError("Invalid endpoint port")
    if parts.scheme == "http" and os.environ.get("RTSEG_LLM_ALLOW_PLAIN_HTTP") != "1":
        try:
            local = ip_address(parts.hostname).is_loopback
        except ValueError:
            local = parts.hostname == "localhost"
        if not local:
            raise ValueError("Plain HTTP requires a loopback address or explicit permission.")
    return parts


def post(url, headers, body, timeout):
    # The timeout bounds the whole call, not each socket read: an endpoint that
    # trickles bytes must not keep the call open past it.
    deadline = time.monotonic() + timeout
    parts = endpoint(url)
    connection = (HTTPSConnection if parts.scheme == "https" else HTTPConnection)(
        parts.hostname, parts.port, timeout=timeout)

    def remaining():
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("Endpoint timed out")
        if connection.sock is not None:
            connection.sock.settimeout(left)
        return left

    try:
        connection.request("GET" if body is None else "POST", parts.path, body, headers)
        remaining()
        response = connection.getresponse()
        data = bytearray()
        while len(data) <= MAX_RESPONSE:
            remaining()
            chunk = response.read1(65536)
            if not chunk:
                break
            data += chunk
        return response.status, bytes(data[:MAX_RESPONSE + 1])
    finally:
        connection.close()


@dataclass(frozen=True)
class Client:
    base: str
    model: str
    key: str = field(repr=False)
    timeout: int
    limit: int
    transport: object = post
    synthetic: bool = False
    max_tokens: int | None = None
    # None: read RTSEG_LLM_PATIENT_DATA_APPROVED. A bool: the portal administrator's setting.
    approved: bool | None = None

    @classmethod
    def configured(cls, transport=post, *, synthetic=False):
        def get(name, default=""):
            return os.environ.get("RTSEG_LLM_" + name, default).strip()

        if not get("BASE_URL") or not get("MODEL"):
            return None
        try:
            timeout = int(get("TIMEOUT_SECONDS", "120"))
            limit = int(get("MAX_INPUT_CHARS", "20000"))
            if min(timeout, limit) <= 0:
                raise ValueError
        except ValueError:
            raise ValueError("Timeout and input limit must be positive integers") from None
        cap = get("MAX_OUTPUT_TOKENS")
        if "RTSEG_LLM_MAX_OUTPUT_TOKENS" in os.environ and (
                not re.fullmatch("[0-9]+", cap) or not int(cap)):
            raise ValueError("RTSEG_LLM_MAX_OUTPUT_TOKENS must be a positive integer.")
        base = get("BASE_URL").rstrip("/")
        endpoint(base)
        return cls(base, get("MODEL"), get("API_KEY"), timeout, limit, transport, synthetic, int(cap) if cap else None)

    def check(self, text):
        if len(text) > self.limit:
            raise ValueError(f"Input has {len(text)} characters, limit is {self.limit}")

    def authorize(self, *, plan=False):
        approved = (os.environ.get("RTSEG_LLM_PATIENT_DATA_APPROVED") == "1"
                    if self.approved is None else self.approved is True)
        if self.synthetic is not True and not approved:
            advice = ("Use --no-model, or --synthetic for invented input." if plan else
                      "Use --synthetic for invented input.")
            raise ValueError("Endpoint approval for patient data is undeclared. " + advice)
        endpoint(self.base)

    def send(self, path, body, headers, timeout):
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        try:
            status, raw = self.transport(self.base + path, headers, body, timeout)
        except TimeoutError:
            raise ValueError("Endpoint timed out") from None
        except (OSError, HTTPException, ValueError, OverflowError):
            raise ValueError("Endpoint request failed") from None
        if len(raw) > MAX_RESPONSE:
            raise ValueError("Endpoint response exceeds 1 MiB.")
        return status, raw

    def models(self):
        """Model names the endpoint lists. Sends no input, so it needs no approval."""
        status, raw = self.send("/models", None, {}, min(self.timeout, LIST_SECONDS))
        if status != 200:
            raise ValueError(f"Endpoint returned HTTP {status}")
        try:
            names = {item["id"] for item in parse(raw)["data"]}
        except (KeyError, TypeError, ValueError, RecursionError):
            raise ValueError("The endpoint did not return a model list.") from None
        return sorted(name for name in names if isinstance(name, str) and re.fullmatch(r"[\x20-\x7e]{1,200}", name)
                      and not (self.key and self.key in name))

    def ask(self, task, data, schema):
        # For structured data, also enforce the limit on the exact serialized
        # user message. Fact questions are fixed protocol context, not input.
        message = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        self.check(data["text"] if task == "facts" else message)
        version, prompt = Path(__file__).with_name(task + ".txt").read_text().split("\n", 1)
        payload = dict(model=self.model, temperature=0, messages=[
            dict(role="system", content=prompt.strip()),
            dict(role="user", content=message)],
            response_format=dict(type="json_schema", json_schema=dict(name=task, schema=schema)))
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        while True:
            self.authorize(plan=task == "plan")
            status, raw = self.send("/chat/completions", json.dumps(payload).encode(),
                                    {"Content-Type": "application/json"}, self.timeout)
            if status == 400 and "response_format" in payload and b"response_format" in raw:
                del payload["response_format"]
                continue
            # Some reasoning models accept only their default temperature and name the
            # output cap max_completion_tokens. Retry once per refused parameter.
            if status == 400 and "temperature" in payload and b"temperature" in raw:
                del payload["temperature"]
                continue
            if status == 400 and "max_tokens" in payload and b"max_tokens" in raw:
                payload["max_completion_tokens"] = payload.pop("max_tokens")
                continue
            if status != 200:
                raise ValueError(f"Endpoint returned HTTP {status}")
            break
        try:
            response = parse(raw)
            choice = response["choices"][0]
            if not isinstance(choice, dict):
                raise TypeError
            # Only a normal end counts as a complete answer; "length", "max_tokens",
            # "incomplete" and any other reason mean the answer may be cut.
            if choice.get("finish_reason") not in COMPLETE + ("content_filter",):
                raise AnswerError(CUT_OFF)
            message = choice["message"]
            if not isinstance(message, dict):
                raise TypeError
            content = message.get("content")
            if (content is None or isinstance(content, str) and not content.strip()) and (
                    message.get("reasoning") or message.get("reasoning_content")):
                raise AnswerError(CUT_OFF)
            if message.get("refusal") or choice.get("finish_reason") == "content_filter":
                raise AnswerError("The model refused to answer.")
            name = response["model"]
            if not isinstance(name, str) or not name.strip() or not isinstance(content, str):
                raise TypeError
            if not content.strip():
                raise EOFError
            fence = re.fullmatch(
                r"(`{3,}|~{3,})[ \t]*[\w.+-]*[ \t]*\r?\n(.*?)\r?\n[ \t]*\1",
                content.strip(), re.DOTALL)
            answer = parse(fence[2] if fence else content)
            if not isinstance(answer, dict):
                raise TypeError
            if self.key and any(self.key in text for text in leaves([name, answer])):
                raise TypeError
        except AnswerError:
            raise
        except EOFError:
            raise ValueError("Endpoint returned an empty answer") from None
        except (KeyError, IndexError, TypeError):
            raise ValueError("Endpoint response has missing or invalid fields") from None
        except (ValueError, RecursionError):
            raise ValueError("Endpoint returned malformed JSON") from None
        return dict(model=name, template_version=version), answer
