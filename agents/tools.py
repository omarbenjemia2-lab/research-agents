import json
import random
import urllib.parse
import urllib.request

API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "research-agents/0.1 (portfolio project)"}


def _get(params: dict, timeout: float) -> dict:
    url = API + "?" + urllib.parse.urlencode({**params, "format": "json"})
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def wikipedia_search(query: str, k: int = 3, timeout: float = 10.0) -> list[dict]:
    """Returns [{title, url, text}] using the intro section of the top k pages."""
    hits = _get({"action": "query", "list": "search", "srsearch": query, "srlimit": k}, timeout)
    ids = [str(h["pageid"]) for h in hits["query"]["search"]]
    if not ids:
        return []

    pages = _get(
        {"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1, "pageids": "|".join(ids)},
        timeout,
    )["query"]["pages"]

    out = []
    for pid in ids:  # keep search ranking order
        p = pages.get(pid)
        if p and p.get("extract"):
            title = p["title"]
            out.append({
                "title": title,
                "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
                "text": p["extract"][:3000],
            })
    return out


def flaky(search_fn, fail_rate: float, seed: int | None = None):
    """Wraps a search tool so it randomly raises. Used to test the failure handling."""
    rng = random.Random(seed)

    def wrapped(query, **kw):
        if rng.random() < fail_rate:
            raise ConnectionError(f"injected failure for {query!r}")
        return search_fn(query, **kw)

    return wrapped
