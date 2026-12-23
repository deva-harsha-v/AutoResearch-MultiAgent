"""
Orchestrator — coordinates SearchAgent → SummaryAgent → CitationAgent → FactCheckAgent
and produces the final research report.
"""

from dataclasses import dataclass
import os
import time
from typing import Any, Callable, Dict, Optional

from google import genai

from agents.citation_agent import CitationAgent
from agents.factcheck_agent import FactCheckAgent, FactCheckReport
from agents.search_agent import SearchAgent
from agents.summary_agent import ResearchSummary, SummaryAgent


EventCallback = Callable[[Dict[str, Any]], None]


@dataclass
class ResearchReport:
    query: str
    summary: ResearchSummary
    fact_check: FactCheckReport
    elapsed_seconds: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "elapsed_seconds": self.elapsed_seconds,
            "summary": self.summary.summary,
            "facts": [
                {
                    "claim": r.claim,
                    "verdict": r.verdict,
                    "confidence": r.confidence,
                    "reasoning": r.reasoning,
                    "source_ref": r.source_ref,
                }
                for r in self.fact_check.results
            ],
            "sources": [
                {
                    "title": s.title,
                    "url": s.url,
                    "domain": s.domain,
                    "snippet": s.snippet,
                    "relevance_score": s.relevance_score,
                    "credibility": s.credibility,
                    "domain_authority": s.domain_authority,
                    "recency": s.recency,
                    "tag": s.tag,
                }
                for s in self.summary.sources_used
            ],
            "confidence": self.fact_check.overall_confidence,
        }

    def display(self):
        print("\n" + "=" * 60)
        print("  RESEARCH REPORT")
        print(f"  Query: {self.query}")
        print(f"  Time:  {self.elapsed_seconds:.1f}s")
        print("=" * 60)

        print("\n📝 SUMMARY")
        print("-" * 40)
        print(self.summary.summary)

        print("\n✅ FACT CHECK RESULTS")
        print("-" * 40)
        for r in self.fact_check.results:
            icon = "✓" if r.verdict == "VERIFIED" else ("✗" if r.verdict == "DISPUTED" else "?")
            pct = int(r.confidence * 100)
            print(f"  {icon} [{pct}%] {r.claim}")
            print(f"       → {r.reasoning}")

        print(f"\n  Overall confidence: {self.fact_check.overall_confidence * 100:.0f}%")

        print("\n🔗 SOURCES")
        print("-" * 40)
        for i, s in enumerate(self.summary.sources_used, 1):
            print(f"  [{i}] {s.title} ({int(s.credibility * 100)}% credibility)")
            print(f"      {s.url}")

        print("\n" + "=" * 60)


class Orchestrator:
    def __init__(self, client: Optional[genai.Client] = None):
        shared_client = client or genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
        self.search_agent = SearchAgent(max_results=5)
        self.summary_agent = SummaryAgent(client=shared_client)
        self.citation_agent = CitationAgent()
        self.fact_agent = FactCheckAgent(client=shared_client)

    def run(self, query: str, on_event: Optional[EventCallback] = None) -> ResearchReport:
        def emit(event_type: str, **payload: Any) -> None:
            if on_event is not None:
                on_event({"type": event_type, **payload})

        print(f"\n🚀 Pipeline started for: '{query}'\n")
        start = time.time()

        # Stage 1 — Search
        emit("agent", id="Search", state="active", msg="fetching live data…")
        emit("log", agent="SearchAgent", cls="search", msg=f"Searching DuckDuckGo for: '{query}'")
        sources = self.search_agent.search(query)
        emit("agent", id="Search", state="done", msg=f"{len(sources)} sources found")
        emit("log", agent="SearchAgent", cls="search", msg=f"Retrieved and ranked {len(sources)} unique sources")

        # Stage 2 — Summarize
        emit("agent", id="Sum", state="active", msg="synthesizing…")
        emit("log", agent="SummaryAgent", cls="sum", msg="Synthesizing summary & key facts via Gemini")
        summary = self.summary_agent.summarize(query, sources)
        emit("agent", id="Sum", state="done", msg=f"{len(summary.key_facts)} facts extracted")
        emit("log", agent="SummaryAgent", cls="sum", msg=f"Extracted {len(summary.key_facts)} grounded key facts")

        # Stage 3 — Citation Scoring
        emit("agent", id="Cite", state="active", msg="scoring sources…")
        emit("log", agent="CitationAgent", cls="cite", msg=f"Scoring {len(sources)} sources on authority, recency & relevance")
        self.citation_agent.score_sources(sources)
        emit("agent", id="Cite", state="done", msg=f"{len(sources)} sources scored")
        emit("log", agent="CitationAgent", cls="cite", msg="Assigned per-source credibility metrics")

        # Stage 4 — Fact Check
        emit("agent", id="Fact", state="active", msg="verifying…")
        emit("log", agent="FactCheckAgent", cls="fact", msg=f"Verifying {len(summary.key_facts)} claims against raw sources")
        fact_check = self.fact_agent.verify(summary)
        verified_count = sum(1 for r in fact_check.results if r.verdict == "VERIFIED")
        total_facts = len(fact_check.results)
        fact_state = "done" if total_facts > 0 and verified_count == total_facts else "warn"
        emit("agent", id="Fact", state=fact_state, msg=f"{verified_count}/{total_facts} verified")
        emit("log", agent="FactCheckAgent", cls="fact", msg=fact_check.summary)

        elapsed = round(time.time() - start, 2)
        print(f"\n✅ Pipeline complete in {elapsed}s")

        return ResearchReport(
            query=query,
            summary=summary,
            fact_check=fact_check,
            elapsed_seconds=elapsed,
        )


_default_orchestrator: Optional[Orchestrator] = None


def get_orchestrator() -> Orchestrator:
    global _default_orchestrator
    if _default_orchestrator is None:
        _default_orchestrator = Orchestrator()
    return _default_orchestrator


def run_pipeline(query: str, on_event: Optional[EventCallback] = None) -> Dict[str, Any]:
    report = get_orchestrator().run(query, on_event=on_event)
    return report.to_dict()
