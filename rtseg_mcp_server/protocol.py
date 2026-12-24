"""Serial, newline-delimited MCP requests and notifications."""
import json
import math

MAX_LINE_BYTES = 1024 * 1024
VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18")


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError
    return number


def error(code, message, request_id=None):
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


class Session:
    def __init__(self, tools):
        self.tools = tools
        self.version = None

    def receive(self, line):
        if len(line) > MAX_LINE_BYTES:
            return error(-32600, "Request line too long.")
        if not line.strip():
            return None
        try:
            msg = json.loads(line.decode("utf-8"), object_pairs_hook=unique,
                             parse_constant=finite, parse_float=finite)
        except (ValueError, RecursionError):
            return error(-32700, "Parse error")
        if isinstance(msg, list):
            if not msg or self.version not in VERSIONS[:2]:
                return error(-32600, "Invalid Request")
            return [reply for item in msg if (reply := self.dispatch(item)) is not None] or None
        return self.dispatch(msg)

    def dispatch(self, msg):
        if not isinstance(msg, dict):
            return error(-32600, "Invalid Request")
        rid = msg.get("id")
        valid_id = type(rid) in (int, str)
        if (msg.get("jsonrpc") == "2.0" and "method" not in msg and "id" in msg
                and (valid_id or rid is None) and (("result" in msg) != ("error" in msg))):
            return None
        if (msg.get("jsonrpc") != "2.0"
                or not isinstance(msg.get("method"), str)
                or ("id" in msg and not valid_id)
                or "result" in msg or "error" in msg):
            return error(-32600, "Invalid Request", rid if valid_id else None)
        # Notifications, including notifications/initialized, never elicit a reply.
        if "id" not in msg:
            return None
        rid, method, params = msg["id"], msg["method"], msg.get("params", {})
        invalid = error(-32602, "Invalid params", rid)
        if not isinstance(params, dict):
            return invalid
        if method == "initialize":
            if self.version:
                return error(-32600, "Already initialized", rid)
            version = params.get("protocolVersion")
            info = params.get("clientInfo")
            if (not isinstance(version, str) or not isinstance(params.get("capabilities"), dict)
                    or not isinstance(info, dict) or not isinstance(info.get("name"), str)
                    or not isinstance(info.get("version"), str)):
                return invalid
            self.version = version if version in VERSIONS else VERSIONS[-1]
            result = dict(protocolVersion=self.version, capabilities={"tools": {}},
                          serverInfo={"name": "rtsegmentator", "version": "1.0"})
        elif method == "ping":
            result = {}
        elif not self.version:
            return error(-32002, "Server not initialized", rid)
        elif method == "tools/list":
            result = {"tools": list(self.tools.definitions.values())}
        elif method == "tools/call":
            name = params.get("name")
            if (not isinstance(name, str) or name not in self.tools.definitions
                    or params.keys() - {"name", "arguments", "_meta"}):
                return invalid
            data, failed = self.tools.call(name, params.get("arguments", {}))
            result = dict(content=[dict(type="text", text=json.dumps(data, separators=(",", ":"), allow_nan=False))],
                          isError=failed)
            if self.version == VERSIONS[-1]:
                result["structuredContent"] = data
        else:
            return error(-32601, "Method not found", rid)
        return {"jsonrpc": "2.0", "id": rid, "result": result}


def serve(tools, source, sink):
    session = Session(tools)
    while line := source.readline(MAX_LINE_BYTES + 1):
        try:
            if len(line) > MAX_LINE_BYTES:
                while line and not line.endswith(b"\n"):
                    line = source.readline(MAX_LINE_BYTES + 1)
                response = error(-32600, "Request line too long.")
            else:
                response = session.receive(line)
            if response is None:
                continue
            encoded = json.dumps(response, separators=(",", ":"), allow_nan=False)
        except Exception:
            encoded = json.dumps(error(-32603, "Internal error"))
        sink.write(encoded.encode("utf-8") + b"\n")
        sink.flush()
