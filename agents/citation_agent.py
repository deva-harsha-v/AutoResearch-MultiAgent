"""
CitationAgent — scores each retrieved source on domain authority, recency,
relevance, and overall credibility.
"""

from datetime import datetime
import re
from typing import List
from agents.search_agent import SearchResult


_ACADEMIC_DOMAINS = (
    ".edu", ".gov", "arxiv.org", "nature.com", "science.org",
    "ieee.org", "acm.org", "nih.gov", "who.int", "springer.com",
    "sciencedirect.com", "pnas.org", "thelancet.com",
)
_MAJOR_NEWS_OR_TECH = (
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "nytimes.com",
    "theguardian.com", "economist.com", "technologyreview.com",
    "arstechnica.com", "wired.com", "github.com", "wikipedia.org",
    "python.org", "docs.", "developer.",
)


class CitationAgent:
    def __init__(self):
        self.name = "CitationAgent"

    def log(self, msg: str):
        print(f"[{self.name}] {msg}")

    def score_sources(self, sources: List[SearchResult]) -> List[SearchResult]:
        """Assign deterministic, per-source credibility, authority, recency, and tag."""
        self.log(f"Scoring {len(sources)} sources for credibility and recency...")
        current_year = datetime.now().year

        for idx, src in enumerate(sources):
            domain = (src.domain or "").lower()
            authority, tag = self._domain_authority(domain)
            recency = self._estimate_recency(f"{src.title} {src.snippet} {src.url}", current_year)
            relevance = src.relevance_score if src.relevance_score > 0 else max(0.5, 0.9 - idx * 0.06)
            depth = min(1.0, len(src.snippet.split()) / 120.0)

            credibility = (
                0.40 * authority
                + 0.30 * relevance
                + 0.15 * recency
                + 0.15 * depth
            )
            src.domain_authority = round(authority, 2)
            src.recency = round(recency, 2)
            src.credibility = round(min(0.99, max(0.30, credibility)), 2)
            src.tag = tag

        self.log(f"All {len(sources)} sources scored.")
        return sources

    def _domain_authority(self, domain: str) -> tuple[float, str]:
        if any(domain.endswith(d) or d in domain for d in _ACADEMIC_DOMAINS):
            return 0.94, "peer-reviewed / official"
        if any(d in domain for d in _MAJOR_NEWS_OR_TECH):
            return 0.86, "trusted publication"
        if domain.endswith(".org"):
            return 0.78, "organization"
        return 0.66, "web source"

    def _estimate_recency(self, text: str, current_year: int) -> float:
        years = [int(y) for y in re.findall(r"\b(20[12]\d)\b", text)]
        if not years:
            return 0.65
        newest = max(years)
        age = max(0, current_year - newest)
        if age == 0:
            return 0.95
        if age == 1:
            return 0.85
        if age <= 3:
            return 0.70
        return 0.50
