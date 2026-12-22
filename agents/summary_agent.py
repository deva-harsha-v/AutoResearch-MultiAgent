"""
SummaryAgent — reads search results and uses Gemini API to produce
a structured research summary + extracted key facts.
"""

from dataclasses import dataclass, field
import json
import os
from typing import List, Optional

from google import genai
from google.genai import types

from agents.search_agent import SearchResult


@dataclass
class ResearchSummary:
    query: str
    summary: str
    key_facts: List[str] = field(default_factory=list)
    sources_used: List[SearchResult] = field(default_factory=list)


class SummaryAgent:
    def __init__(self, client: Optional[genai.Client] = None, model: Optional[str] = None):
        self.name = "SummaryAgent"
        self.client = client or genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")

    def log(self, msg: str):
        print(f"[{self.name}] {msg}")

    def summarize(self, query: str, sources: List[SearchResult]) -> ResearchSummary:
        self.log(f"Received {len(sources)} sources from SearchAgent")
        if not sources:
            return ResearchSummary(
                query=query,
                summary=f"No live web sources were retrieved for '{query}'.",
                key_facts=[],
                sources_used=[],
            )

        context = self._build_context(sources)
        self.log("Calling Gemini API for synthesis...")
        summary_text, facts = self._call_llm(query, context)
        self.log(f"Extraction complete. {len(facts)} key facts generated.")

        return ResearchSummary(
            query=query,
            summary=summary_text,
            key_facts=facts,
            sources_used=sources,
        )

    def _build_context(self, sources: List[SearchResult]) -> str:
        """Build a numbered source block that the LLM can cite by index."""
        parts = []
        for i, s in enumerate(sources, 1):
            parts.append(
                f"[Source {i}] {s.title}\n"
                f"Domain: {s.domain}\n"
                f"Snippet: {s.snippet}\n"
                f"URL: {s.url}"
            )
        return "\n\n".join(parts)

    def _call_llm(self, query: str, context: str):
        prompt = f"""You are a research summarizer. Your ONLY job is to synthesize the sources below.

STRICT RULES:
- Use ONLY information explicitly stated in the numbered sources below.
- Do NOT use your training knowledge. Do NOT add any information not present in the sources.
- Every sentence in your summary must be traceable to a specific source.
- Key facts must be specific (include numbers, names, dates, percentages where available).
- If a source contains no relevant information, skip it.

QUERY: {query}

SOURCES:
{context}

Return a JSON object with:
- "summary": 3-4 sentence summary using ONLY the source content above, citing sources inline as [Source 1], [Source 2], etc.
- "key_facts": list of up to 5 specific facts, each prefixed with "Specific fact from Source N: ..."."""

        schema = {
            "type": "OBJECT",
            "properties": {
                "summary": {"type": "STRING"},
                "key_facts": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"},
                },
            },
            "required": ["summary", "key_facts"],
        }

        raw_text = ""
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )
            raw_text = (response.text or "").strip().replace("```json", "").replace("```", "").strip()
            parsed = json.loads(raw_text)
            summary = parsed.get("summary", "")
            facts = parsed.get("key_facts", [])
            return summary, facts

        except json.JSONDecodeError:
            self.log("JSON parse failed, using raw text as summary")
            return raw_text, []
        except Exception as e:
            self.log(f"Gemini API error: {e}")
            return f"Research summary for '{query}' could not be generated.", []
