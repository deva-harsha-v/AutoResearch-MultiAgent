"""
SearchAgent — retrieves and ranks web sources for a given query.
Uses DuckDuckGo via duckduckgo-search and optionally enriches snippets
with extracted page text.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from html.parser import HTMLParser
import math
import re
import time
from typing import List

from duckduckgo_search import DDGS
import requests


class _TextExtractor(HTMLParser):
    """Lightweight stdlib HTML-to-text extractor skipping script/style tags."""

    def __init__(self):
        super().__init__()
        self._skip = False
        self._chunks: List[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "noscript", "svg"}:
            self._skip = True

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript", "svg"}:
            self._skip = False

    def handle_data(self, data):
        if not self._skip:
            text = data.strip()
            if text:
                self._chunks.append(text)

    def get_text(self) -> str:
        return re.sub(r"\s+", " ", " ".join(self._chunks)).strip()


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str
    relevance_score: float = 0.0
    domain: str = ""
    credibility: float = 0.0
    domain_authority: float = 0.0
    recency: float = 0.0
    tag: str = "web source"


class SearchAgent:
    def __init__(self, max_results: int = 5, fetch_pages: bool = True):
        self.max_results = max_results
        self.fetch_pages = fetch_pages
        self.name = "SearchAgent"

    def log(self, msg: str):
        print(f"[{self.name}] {msg}")

    def search(self, query: str) -> List[SearchResult]:
        self.log(f"Decomposing query: '{query}'")
        sub_queries = self._build_queries(query)

        self.log(f"Dispatching {len(sub_queries)} sub-queries...")
        all_results: List[SearchResult] = []
        seen_urls = set()

        with DDGS() as ddgs:
            for idx, q in enumerate(sub_queries):
                try:
                    hits = list(ddgs.text(q, max_results=6))
                    for h in hits:
                        url = h.get("href", "")
                        if url and url not in seen_urls:
                            seen_urls.add(url)
                            domain = re.sub(r"https?://(www\.)?", "", url).split("/")[0]
                            all_results.append(SearchResult(
                                title=h.get("title", ""),
                                url=url,
                                snippet=h.get("body", ""),
                                domain=domain,
                            ))
                    if idx < len(sub_queries) - 1:
                        time.sleep(0.3)
                except Exception as e:
                    self.log(f"Sub-query failed for '{q}': {e}")

        self.log(f"Retrieved {len(all_results)} unique candidate documents")
        ranked = self._rank(all_results, query)
        top = ranked[:self.max_results]

        if self.fetch_pages and top:
            self._enrich_snippets(top)

        self.log(f"Top {len(top)} sources selected. Passing to SummaryAgent.")
        return top

    def _build_queries(self, query: str) -> List[str]:
        """Three focused sub-queries using the current year dynamically."""
        year = datetime.now().year
        return [
            query,
            f"{query} {year - 1} {year} latest news",
            f"{query} research analysis findings",
        ]

    def _enrich_snippets(self, results: List[SearchResult]) -> None:
        """Fetch page text concurrently to enrich short search snippets."""
        with ThreadPoolExecutor(max_workers=min(len(results), 5)) as pool:
            futures = {pool.submit(self._fetch_page_excerpt, r.url): r for r in results}
            for fut in as_completed(futures):
                result = futures[fut]
                try:
                    excerpt = fut.result()
                    if excerpt and len(excerpt) > len(result.snippet):
                        result.snippet = excerpt
                except Exception:
                    pass

    def _fetch_page_excerpt(self, url: str, timeout: int = 4, max_chars: int = 1500) -> str:
        """Download an HTML page and extract a clean text excerpt."""
        resp = requests.get(
            url,
            timeout=timeout,
            headers={"User-Agent": "AutoResearch-MultiAgent/2.1"},
        )
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "")
        if "text/html" not in content_type and "text/plain" not in content_type:
            return ""
        parser = _TextExtractor()
        parser.feed(resp.text[:100_000])
        text = parser.get_text()
        if len(text) <= max_chars:
            return text
        return text[:max_chars].rsplit(" ", 1)[0] + "..."

    def _rank(self, results: List[SearchResult], query: str) -> List[SearchResult]:
        """TF-IDF style relevance scoring with title and snippet-length signals."""
        if not results:
            return results

        unique_terms = list(dict.fromkeys(self._tokenise(query)))
        corpus = [self._tokenise(r.title + " " + r.snippet) for r in results]
        n_docs = len(corpus)

        idf = {}
        for term in unique_terms:
            df = sum(1 for doc in corpus if term in doc)
            idf[term] = math.log((n_docs + 1) / (df + 1)) + 1

        raw_scores: List[float] = []
        for i, result in enumerate(results):
            doc_terms = corpus[i]
            doc_len = max(len(doc_terms), 1)

            score = 0.0
            for term in unique_terms:
                tf = doc_terms.count(term) / doc_len
                score += tf * idf.get(term, 0.0)

            title_terms = self._tokenise(result.title)
            title_overlap = sum(1 for t in unique_terms if t in title_terms)
            score += 0.3 * (title_overlap / max(len(unique_terms), 1))

            snippet_len = len(result.snippet.split())
            score += 0.05 * min(snippet_len / 100, 1.0)
            raw_scores.append(score)

        max_score = max(raw_scores) if raw_scores else 1.0
        max_score = max(max_score, 1e-6)
        for result, raw in zip(results, raw_scores):
            # Normalize to 0.35 - 0.99 range for clean UI display while preserving order
            normalized = 0.35 + 0.64 * (raw / max_score)
            result.relevance_score = round(min(0.99, normalized), 2)

        return sorted(results, key=lambda x: x.relevance_score, reverse=True)

    def _tokenise(self, text: str) -> List[str]:
        """Lowercase, remove punctuation, strip stopwords."""
        stopwords = {
            "the", "a", "an", "and", "or", "but", "in", "on", "at", "to",
            "for", "of", "with", "by", "from", "is", "are", "was", "were",
            "it", "its", "this", "that", "as", "be", "been", "has", "have",
        }
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        return [t for t in tokens if t not in stopwords and len(t) > 1]
