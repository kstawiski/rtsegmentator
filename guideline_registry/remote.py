"""Read bibliographic metadata and society indexes. Never retain response bodies."""

import json
import os
import re
import subprocess
import time
import xml.etree.ElementTree as ET
from hashlib import sha256
from html.parser import HTMLParser
from urllib.error import HTTPError
from urllib.parse import quote, quote_plus, unquote_plus, urlencode, urljoin, urlsplit
from urllib.request import Request, urlopen


class Response(bytes):
    charset = None


class QueryError(ValueError):
    """Only these error messages may be printed in the report."""


def download(url):
    with urlopen(Request(url, headers={"User-Agent": "ReferenceClient/1.0"}), timeout=30) as response:
        body = Response(response.read())
        body.charset = response.headers.get_content_charset()
        return body


class Client:
    def __init__(self, read=download):
        self.read = read
        self.next_request = 0

    def request(self, url):
        for attempt in range(3):
            time.sleep(max(0, self.next_request - time.monotonic()))
            self.next_request = time.monotonic() + 0.35
            try:
                return self.read(url)
            except OSError as error:
                if isinstance(error, HTTPError) and 400 <= error.code < 500 and error.code not in (408, 429):
                    raise
                if attempt == 2:
                    raise
                time.sleep(2**attempt)

    def pubmed(self, method, **params):
        params.update(tool="reference_client", db="pubmed", retmode="xml")
        key = os.environ.get("NCBI_API_KEY")
        if key:
            params["api_key"] = key
        url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/{method}.fcgi?"
        root = ET.fromstring(self.request(url + urlencode(params)))
        if root.find(".//ERROR") is not None or root.find(".//ErrorList") is not None:
            errors = [*root.iter("ERROR"), *root.iter("ErrorList")]
            message = " ".join(f"{node.tag} {node.text or ''}" for error in errors for node in error.iter())
            if key:
                for value in (key, quote(key, safe=""), quote_plus(key)):
                    message = message.replace(value, "[redacted]")
            raise QueryError(message)
        return root

    def search(self, query, since, today):
        dates = dict(datetype="edat", mindate=since, maxdate=today) if since else {}
        root = self.pubmed("esearch", term=query, retmax=9999, **dates)
        ids = [i.text for i in root.findall("IdList/Id")]
        count = int(root.findtext("Count"))
        if count > 9999:
            raise QueryError("More than 9,999 hits. Split this strategy")
        if (
            len(set(ids)) != count
            or len(ids) != count
            or any(not re.fullmatch("[1-9][0-9]*", i or "") for i in ids)
        ):
            raise QueryError("incomplete PubMed ID list")
        return ids

    def fetch(self, ids):
        root = self.pubmed("efetch", id=",".join(ids))
        items = {}
        for node in root:
            if node.tag not in ("PubmedArticle", "PubmedBookArticle"):
                continue
            try:
                item = article(node)
            except (AttributeError, KeyError, TypeError, ValueError):
                # The caller flags each missing PMID against its strategies and source.
                continue
            items[item["pmid"]] = item
        return items

    def work(self, doi):
        doi = normalize(doi)
        data = json.loads(self.request("https://api.crossref.org/works/" + quote(doi, safe="/")))
        work = data["message"]
        if normalize(work["DOI"]) != normalize(doi):
            raise ValueError("Crossref DOI mismatch")
        return work

    def crossref(self, doi):
        work = self.work(doi)
        return {k: work[k] for k in ("update-to", "updated-by", "relation") if work.get(k)}

    def agency(self, doi):
        doi = normalize(doi)
        url = "https://doi.org/doiRA/" + quote(doi, safe="/")
        (entry,) = json.loads(self.request(url))
        agency = entry["RA"].strip()
        if normalize(entry["DOI"]) != doi or not agency or entry.get("status"):
            raise ValueError("Invalid DOI agency response")
        return agency

    def links(self, url):
        parser = Links(url)
        body = self.request(url)
        if urlsplit(url).path.endswith(".xml"):
            root = ET.fromstring(body)
            links = [dict(target=loc.text.strip(), text=node.findtext("{*}lastmod", default=""))
                     for node in root.findall("{*}url") for loc in node.findall("{*}loc")
                     if loc.text and urlsplit(loc.text.strip()).scheme in ("http", "https")]
            if not links:
                raise ValueError("empty sitemap")
            return links
        parser.feed(decode(body))
        parser.close()
        if not parser.links:
            raise ValueError("empty index")
        return sorted(parser.links, key=lambda x: (x["target"], x["text"]))

    def document(self, url, pattern=None, revision_pattern=None):
        body = self.request(url)
        if body.startswith(b"%PDF"):
            text = subprocess.run(
                ["pdftotext", "-enc", "UTF-8", "-", "-"],
                input=body,
                capture_output=True,
                check=True,
                timeout=30,
            ).stdout.decode()
        else:
            parser = VisibleText()
            parser.feed(decode(body))
            parser.close()
            text = "".join(parser.parts)
        text = " ".join(text.split())
        if not text:
            raise ValueError("empty document")
        if pattern:
            match = re.search(pattern, text)
            if not match or not match[0]:
                raise ValueError("version pattern did not match")
            if revision_pattern:
                markers = [m[0] for m in re.finditer(revision_pattern, text)]
                if not markers or not all(markers):
                    raise ValueError("revision pattern did not match nonempty text")
                return dict(version=match[0], revision_digest=sha256(json.dumps(markers).encode()).hexdigest())
            return match[0]
        return sha256(text.encode()).hexdigest()


class VisibleText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = []

    blocks = {
        "address",
        "article",
        "aside",
        "blockquote",
        "br",
        "div",
        "footer",
        "header",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "td",
        "th",
        "tr",
        "ul",
    }
    void = {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if not self.hidden and tag in self.blocks:
            self.parts.append(" ")
        if tag not in self.void and (
            self.hidden
            or tag in ("head", "script", "style", "template", "noscript")
            or "hidden" in attrs
            or re.search(
                r"(display\s*:\s*none|visibility\s*:\s*hidden)", attrs.get("style") or "", re.IGNORECASE
            )
        ):
            self.hidden.append(tag)

    def handle_endtag(self, tag):
        if self.hidden and tag in self.hidden:
            while self.hidden.pop() != tag:
                pass
        elif not self.hidden and tag in self.blocks:
            self.parts.append(" ")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def decode(body):
    meta = re.search(rb"""<meta\b[^>]*?charset\s*=\s*["']?\s*([\w.-]+)""", body, re.IGNORECASE)
    for charset in (getattr(body, "charset", None), meta and meta[1].decode(), "utf-8"):
        if charset:
            try:
                return body.decode(charset)
            except (LookupError, UnicodeError):
                pass
    return body.decode("latin-1")


def filtered(links, patterns=(), *, allow_empty=False):
    result = set()
    for link in links:
        url = urlsplit(link["target"])
        if url.path.startswith("/cdn-cgi/"):
            continue
        query = "&".join(
            field
            for field in url.query.split("&")
            if unquote_plus(field.partition("=")[0]).lower() not in ("state", "nonce")
        )
        target = url._replace(fragment="", query=query).geturl()
        if not any(re.search(pattern, target) for pattern in patterns):
            result.add((target, link["text"]))
    if not result and not allow_empty:
        raise ValueError("empty index after filtering")
    return [dict(text=text, target=target) for target, text in sorted(result)]


def normalize(doi):
    return re.sub(
        r"^(?:doi:\s*)?(?:https?://)?(?:(?:dx\.)?doi\.org/)?", "", (doi or "").strip().lower()
    ).strip()


def content(node, path):
    element = node.find(path)
    return " ".join("".join(element.itertext()).split()) if element is not None else None


def article(node):
    # Bookshelf guidelines use BookDocument and may have no personal author.
    book = node.find("BookDocument")
    if book is None:
        paper = node.find("MedlineCitation/Article")
        pmid = node.findtext("MedlineCitation/PMID")
        journal = content(paper, "Journal/Title")
        date = paper.find("Journal/JournalIssue/PubDate")
        title = content(paper, "ArticleTitle") or content(paper, "VernacularTitle")
        types = paper.findall("PublicationTypeList/PublicationType")
    else:
        paper = book
        pmid = book.findtext("PMID")
        journal = content(book, "Book/CollectionTitle") or content(book, "Book/BookTitle")
        date = book.find("Book/PubDate")
        title = content(book, "ArticleTitle") or content(book, "Book/BookTitle")
        types = book.findall("PublicationType")
    id_path = "PubmedData" if book is None else "BookDocument"
    ids = {i.get("IdType"): i.text for i in node.findall(id_path + "/ArticleIdList/ArticleId")}
    author = paper.find("AuthorList/Author")
    first = None
    if author is not None:
        first = content(author, "CollectiveName") or " ".join(
            filter(
                None,
                [
                    content(author, "ForeName") or content(author, "Initials"),
                    content(author, "LastName"),
                    content(author, "Suffix"),
                ],
            )
        )
    if date is None:
        date = paper.find("ArticleDate")
    published = " ".join(" ".join(date.itertext()).split())
    if not title or not published or not journal:
        raise ValueError("missing citation")
    year = re.search(r"(?<!\d)(?:19\d\d|20\d\d|2100)(?!\d)", published)
    return dict(
        pmid=pmid,
        pmcid=ids.get("pmc"),
        doi=normalize(ids.get("doi") or paper.findtext("ELocationID[@EIdType='doi']")) or None,
        title=title,
        first_author=first,
        journal=journal,
        year=int(year[0]) if year else None,
        publication_date=published,
        publication_types=[i.text for i in types],
        comments=[
            dict(type=c.attrib["RefType"], pmid=c.findtext("PMID"), citation=content(c, "RefSource"))
            for c in node.findall("MedlineCitation/CommentsCorrectionsList/CommentsCorrections")
        ],
    )


class Links(HTMLParser):
    def __init__(self, url):
        super().__init__()
        self.url = url
        self.links = []
        self.target = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a":
            self.target = urljoin(self.url, attrs["href"]) if attrs.get("href") else None
            self.parts = []
        elif tag == "img" and self.target:
            self.parts.append(attrs.get("alt") or "")

    def handle_data(self, data):
        if self.target:
            self.parts.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self.target:
            if urlsplit(self.target).scheme in {"https", "http"}:
                link = dict(text=" ".join("".join(self.parts).split()), target=self.target)
                if link not in self.links:
                    self.links.append(link)
            self.target = None
