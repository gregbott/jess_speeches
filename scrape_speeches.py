"""Scrape all PCAOB speeches via Hawksearch API, extract keywords, save as JSON + Parquet."""

import json
import logging
import re
import time
from html.parser import HTMLParser
from io import StringIO
from pathlib import Path

import polars as pl
import requests
import yake
from urllib3.util.retry import Retry
from requests.adapters import HTTPAdapter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

DATA_DIR = Path("data")
RAW_PATH = DATA_DIR / "speeches_raw.json"
JSON_PATH = DATA_DIR / "speeches.json"
PARQUET_PATH = DATA_DIR / "speeches.parquet"

API_URL = "https://essearchapi-na.hawksearch.com/api/v2/search/"
CLIENT_GUID = "e962e95324cb46ef8955c0b09a3904b9"
INDEX_NAME = "pcaob.20250512.135851.all-data-types"
PAGE_SIZE = 96
REQUEST_DELAY = 5  # seconds between API calls

PCAOB_BASE = "https://pcaobus.org"


# --- HTML stripping ---

class _HTMLStripper(HTMLParser):
    def __init__(self):
        super().__init__()
        self.text = StringIO()

    def handle_data(self, d):
        self.text.write(d)

    def handle_entityref(self, name):
        self.text.write(f"&{name};")

    def handle_charref(self, name):
        self.text.write(f"&#{name};")


def strip_html(html: str) -> str:
    s = _HTMLStripper()
    s.feed(html)
    return s.text.getvalue()


# --- HTTP session ---

def create_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=5,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


# --- API fetching ---

def build_payload(page: int) -> dict:
    return {
        "ClientGuid": CLIENT_GUID,
        "IndexName": INDEX_NAME,
        "FacetSelections": {"contenttypelabel": ["Speech"]},
        "PageNo": page,
        "MaxPerPage": PAGE_SIZE,
        "SortBy": "score",
    }


def fetch_page(session: requests.Session, page: int) -> dict:
    resp = session.post(API_URL, json=build_payload(page), timeout=30)
    resp.raise_for_status()
    return resp.json()


def extract_field(result: dict, field: str) -> str | list | None:
    """Get a field value from a Hawksearch result document."""
    doc = result.get("Document", {})
    values = doc.get(field, [])
    if isinstance(values, list):
        if len(values) == 1:
            return values[0]
        if len(values) == 0:
            return None
        return values
    return values


def parse_result(result: dict) -> dict:
    """Convert a Hawksearch result into our speech dict."""
    url_path = extract_field(result, "pageurl") or ""
    url = f"{PCAOB_BASE}{url_path}" if url_path.startswith("/") else url_path

    # eventtypes and topics are always lists
    eventtypes_raw = extract_field(result, "eventtypes")
    if eventtypes_raw is None:
        eventtypes = []
    elif isinstance(eventtypes_raw, str):
        eventtypes = [eventtypes_raw]
    else:
        eventtypes = eventtypes_raw

    topics_raw = extract_field(result, "topics")
    if topics_raw is None:
        topics = []
    elif isinstance(topics_raw, str):
        topics = [topics_raw]
    else:
        topics = topics_raw

    return {
        "url": url,
        "title": extract_field(result, "title") or "",
        "speaker": extract_field(result, "speaker") or "",
        "articlestartdate": extract_field(result, "articlestartdate") or "",
        "publicationdate": extract_field(result, "publicationdate") or "",
        "location": extract_field(result, "location") or "",
        "eventtypes": eventtypes,
        "eventname": extract_field(result, "eventname") or "",
        "topics": topics,
        "pagecontent": extract_field(result, "pagecontent") or "",
        "lastmodified": extract_field(result, "lastmodified") or "",
        "id": extract_field(result, "id") or "",
    }


def fetch_all_speeches() -> list[dict]:
    """Fetch all speeches via API pagination with checkpoint resumption."""
    DATA_DIR.mkdir(exist_ok=True)

    # Load checkpoint if it exists
    all_speeches = []
    pages_fetched = 0
    if RAW_PATH.exists():
        with open(RAW_PATH) as f:
            all_speeches = json.load(f)
        pages_fetched = len(all_speeches) // PAGE_SIZE
        log.info("Resuming from checkpoint: %d speeches (%d pages)", len(all_speeches), pages_fetched)

    session = create_session()

    # Discover total pages from first request (or next request if resuming)
    first_page = pages_fetched + 1
    log.info("Fetching page %d...", first_page)
    data = fetch_page(session, first_page)

    pagination = data.get("Pagination", {})
    n_results = pagination.get("NofResults", 0)
    n_pages = pagination.get("NofPages", 0)

    if n_results == 0:
        log.error("API returned 0 results — the index name may be stale. Check %s", INDEX_NAME)
        raise SystemExit(1)

    log.info("Total results: %d, Total pages: %d", n_results, n_pages)

    results = data.get("Results", [])
    for r in results:
        all_speeches.append(parse_result(r))

    # Save checkpoint
    with open(RAW_PATH, "w") as f:
        json.dump(all_speeches, f)

    # Fetch remaining pages
    for page in range(first_page + 1, n_pages + 1):
        log.info("Fetching page %d/%d...", page, n_pages)
        time.sleep(REQUEST_DELAY)
        data = fetch_page(session, page)
        results = data.get("Results", [])
        for r in results:
            all_speeches.append(parse_result(r))

        # Save checkpoint after each page
        with open(RAW_PATH, "w") as f:
            json.dump(all_speeches, f)

    log.info("Fetched %d speeches total", len(all_speeches))
    return all_speeches


# --- Keyword extraction ---

def extract_keywords(text: str, n: int = 3, top: int = 15) -> tuple[list[str], dict[str, float]]:
    """Extract keywords from text using YAKE."""
    kw_extractor = yake.KeywordExtractor(
        lan="en",
        n=n,
        dedupLim=0.9,
        dedupFunc="seqm",
        top=top,
    )
    keywords_with_scores = kw_extractor.extract_keywords(text)
    keywords = [kw for kw, _ in keywords_with_scores]
    scores = {kw: round(score, 6) for kw, score in keywords_with_scores}
    return keywords, scores


def add_keywords(speeches: list[dict]) -> list[dict]:
    """Add YAKE keywords to each speech."""
    log.info("Extracting keywords for %d speeches...", len(speeches))
    for i, speech in enumerate(speeches):
        try:
            plain_text = strip_html(speech.get("pagecontent", ""))
            # Clean up whitespace
            plain_text = re.sub(r"\s+", " ", plain_text).strip()
            if len(plain_text) < 50:
                speech["keywords"] = []
                speech["keyword_scores"] = {}
                continue
            keywords, scores = extract_keywords(plain_text)
            speech["keywords"] = keywords
            speech["keyword_scores"] = scores
        except Exception:
            log.warning("Keyword extraction failed for speech %d: %s", i, speech.get("title", "?"), exc_info=True)
            speech["keywords"] = []
            speech["keyword_scores"] = {}
        if (i + 1) % 100 == 0:
            log.info("  Keywords extracted: %d/%d", i + 1, len(speeches))
    log.info("Keyword extraction complete")
    return speeches


# --- Output ---

def save_json(speeches: list[dict]) -> None:
    """Save speeches as JSON keyed by URL."""
    keyed = {s["url"]: s for s in speeches}
    with open(JSON_PATH, "w") as f:
        json.dump(keyed, f, indent=2)
    log.info("Saved %d speeches to %s", len(keyed), JSON_PATH)


def save_parquet(speeches: list[dict]) -> None:
    """Save speeches as a flat Parquet table."""
    rows = []
    for s in speeches:
        rows.append({
            "url": s["url"],
            "title": s["title"],
            "speaker": s["speaker"],
            "speech_date": s["articlestartdate"] or None,
            "publication_date": s["publicationdate"] or None,
            "location": s["location"],
            "event_name": s["eventname"],
            "event_types": s["eventtypes"],
            "topics": s["topics"],
            "text": strip_html(s.get("pagecontent", "")),
            "keywords": s["keywords"],
            "last_modified": s["lastmodified"] or None,
            "id": s["id"],
        })

    df = pl.DataFrame(rows)

    # Parse date columns (dates include timezone offsets like -06:00)
    for col in ("speech_date", "publication_date", "last_modified"):
        df = df.with_columns(
            pl.col(col)
            .str.slice(0, 19)  # strip timezone offset, keep YYYY-MM-DDTHH:MM:SS
            .str.to_datetime(format="%Y-%m-%dT%H:%M:%S", strict=False)
            .alias(col)
        )

    df.write_parquet(PARQUET_PATH)
    log.info("Saved %d rows to %s", len(df), PARQUET_PATH)


# --- Main ---

def main():
    speeches = fetch_all_speeches()
    speeches = add_keywords(speeches)
    save_json(speeches)
    save_parquet(speeches)
    log.info("Done! %d speeches scraped.", len(speeches))


if __name__ == "__main__":
    main()
