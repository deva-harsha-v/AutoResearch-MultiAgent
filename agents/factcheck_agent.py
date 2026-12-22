"""
FactCheckAgent — verifies each extracted fact concurrently against raw source
snippets using Gemini structured JSON output.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from typing import List, Optional

from google import genai
from google.genai import types

from agents.search_agent import SearchResult
from agents.summary_agent import ResearchSummary


@dataclass
class FactResult:
    claim: str
    verdict: str        # "VERIFIED" | "UNVERIFIED" | "DISPUTED"
    confidence: float   # 0.0 - 1.0
    reasoning: str
    source_ref: str     # which source(s) support or contradict this fact


@dataclass
class FactCheckReport:
    query: str
    results: List[FactResult]
    overall_confidence: float
    summary: str


class FactCheckAgent:
    def __init__(self, client: Optional[genai.Client] = None, model: Optional[str] = None):
        self.name = "FactCheckAgent"
        self.client = client or genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")

    def log(self, msg: str):
        print(f"[{self.name}] {msg}")

    def verify(self, research: ResearchSummary) -> FactCheckReport:
        self.log(f"Received {len(research.key_facts)} facts from SummaryAgent")
        if not research.key_facts:
            return FactCheckReport(
                query=research.query,
                results=[],
                overall_confidence=0.0,
                summary="0/0 claims verified. Overall confidence: 0%",
            )

        self.log("Cross-referencing facts concurrently against raw source snippets...")
        source_context = self._build_source_context(research.sources_used)

        with ThreadPoolExecutor(max_workers=min(len(research.key_facts), 5)) as pool:
            results = list(
                pool.map(
                    lambda fact: self._check_fact(fact, research.query, source_context),
                    research.key_facts,
                )
            )

        verified = [r for r in results if r.verdict == "VERIFIED"]
        overall = round(sum(r.confidence for r in results) / max(len(results), 1), 2)

        self.log(f"Verified {len(verified)}/{len(results)} claims. Avg confidence: {overall:.2f}")

        return FactCheckReport(
            query=research.query,
            results=results,
            overall_confidence=overall,
            summary=f"{len(verified)}/{len(results)} claims verified. Overall confidence: {overall*100:.0f}%",
        )

    def _build_source_context(self, sources: List[SearchResult]) -> str:
        """Build raw source context so each fact is grounded in actual evidence."""
        parts = []
        for i, s in enumerate(sources, 1):
            parts.append(
                f"[Source {i}] {s.title}\n"
                f"Domain: {s.domain}\n"
                f"Content: {s.snippet}"
            )
        return "\n\n".join(parts)

    def _check_fact(self, claim: str, query: str, source_context: str) -> FactResult:
        prompt = f"""You are a fact-checking agent. Verify the claim below using ONLY the source snippets provided.

CLAIM: {claim}

RAW SOURCE SNIPPETS (from live web search about "{query}"):
{source_context}

INSTRUCTIONS:
- VERIFIED: The claim is directly and explicitly supported by at least one source snippet.
- UNVERIFIED: No source snippet mentions this claim — it may be true but is not in these sources.
- DISPUTED: A source snippet contradicts or significantly conflicts with this claim.
- confidence: How explicitly does the best-matching source support the claim (0.10 to 0.99)?
- source_ref: Name the specific source (e.g. "Source 2 — Reuters") that most supports or disputes the claim."""

        schema = {
            "type": "OBJECT",
            "properties": {
                "verdict": {"type": "STRING", "enum": ["VERIFIED", "UNVERIFIED", "DISPUTED"]},
                "confidence": {"type": "NUMBER"},
                "reasoning": {"type": "STRING"},
                "source_ref": {"type": "STRING"},
            },
            "required": ["verdict", "confidence", "reasoning", "source_ref"],
        }

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )
            raw = (response.text or "").strip().replace("```json", "").replace("```", "").strip()
            parsed = json.loads(raw)
            conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.5))))
            return FactResult(
                claim=claim,
                verdict=parsed.get("verdict", "UNVERIFIED"),
                confidence=round(conf, 2),
                reasoning=parsed.get("reasoning", ""),
                source_ref=parsed.get("source_ref", ""),
            )
        except Exception as e:
            self.log(f"Fact check failed for claim: {e}")
            return FactResult(
                claim=claim,
                verdict="UNVERIFIED",
                confidence=0.4,
                reasoning="Could not verify automatically.",
                source_ref="",
            )
