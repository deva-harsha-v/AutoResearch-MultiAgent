"""Unit and API tests for AutoResearch-MultiAgent."""

from datetime import datetime
import json
from types import SimpleNamespace

import pytest

from agents.citation_agent import CitationAgent
from agents.factcheck_agent import FactCheckAgent
from agents.search_agent import SearchAgent, SearchResult
from agents.summary_agent import ResearchSummary, SummaryAgent
import app as flask_app
from pipeline.orchestrator import Orchestrator


class _FakeModels:
    def __init__(self, payload):
        self._payload = payload

    def generate_content(self, **kwargs):
        return SimpleNamespace(text=json.dumps(self._payload))


class _FakeClient:
    def __init__(self, payload):
        self.models = _FakeModels(payload)


def test_search_agent_build_queries_uses_current_year():
    agent = SearchAgent(fetch_pages=False)
    queries = agent._build_queries("quantum computing")
    year = datetime.now().year
    assert len(queries) == 3
    assert str(year) in queries[1]
    assert str(year - 1) in queries[1]


def test_search_agent_rank_deduplicates_and_normalizes():
    agent = SearchAgent(fetch_pages=False)
    results = [
        SearchResult(
            title="Quantum computing breakthroughs",
            url="https://nature.com/q",
            snippet="Quantum computing research advances rapidly in 2026 with error correction.",
            domain="nature.com",
        ),
        SearchResult(
            title="Cooking recipes",
            url="https://example.com/food",
            snippet="Best pasta recipes for dinner tonight.",
            domain="example.com",
        ),
    ]
    ranked = agent._rank(results, "quantum quantum computing")
    assert ranked[0].url == "https://nature.com/q"
    assert 0.35 <= ranked[0].relevance_score <= 0.99
    assert ranked[0].relevance_score > ranked[1].relevance_score


def test_citation_agent_scores_sources():
    agent = CitationAgent()
    year = datetime.now().year
    sources = [
        SearchResult(
            title="Peer-reviewed study",
            url="https://www.nature.com/articles/123",
            snippet=f"Published in {year} with detailed methodology " + ("data " * 40),
            domain="nature.com",
            relevance_score=0.92,
        ),
        SearchResult(
            title="Random blog",
            url="https://myblog.example.com/post",
            snippet="Short post.",
            domain="myblog.example.com",
            relevance_score=0.55,
        ),
    ]
    scored = agent.score_sources(sources)
    assert scored[0].credibility > scored[1].credibility
    assert scored[0].tag == "peer-reviewed / official"
    assert scored[1].tag == "web source"


def test_summary_and_factcheck_agents_with_mock_client():
    sources = [
        SearchResult(
            title="Fusion Milestone",
            url="https://science.org/fusion",
            snippet="Net energy gain was achieved in 2025.",
            domain="science.org",
            relevance_score=0.9,
        )
    ]
    sum_client = _FakeClient({
        "summary": "Fusion achieved net energy gain [Source 1].",
        "key_facts": ["Specific fact from Source 1: Net energy gain was achieved in 2025."],
    })
    summary = SummaryAgent(client=sum_client).summarize("fusion", sources)
    assert "Source 1" in summary.summary
    assert len(summary.key_facts) == 1

    fact_client = _FakeClient({
        "verdict": "VERIFIED",
        "confidence": 0.93,
        "reasoning": "Directly stated in Source 1.",
        "source_ref": "Source 1 — science.org",
    })
    report = FactCheckAgent(client=fact_client).verify(summary)
    assert report.overall_confidence == 0.93
    assert report.results[0].verdict == "VERIFIED"
    assert report.results[0].source_ref == "Source 1 — science.org"


def test_orchestrator_emits_events(monkeypatch):
    fake_client = _FakeClient({
        "summary": "Summary [Source 1].",
        "key_facts": ["Fact 1"],
        "verdict": "VERIFIED",
        "confidence": 0.88,
        "reasoning": "Supported by Source 1.",
        "source_ref": "Source 1",
    })
    orch = Orchestrator(client=fake_client)
    monkeypatch.setattr(
        orch.search_agent,
        "search",
        lambda q: [
            SearchResult(
                title="Doc",
                url="https://arxiv.org/abs/1",
                snippet="Fact 1 details.",
                domain="arxiv.org",
                relevance_score=0.9,
            )
        ],
    )
    events = []
    report = orch.run("test query", on_event=events.append)
    assert report.query == "test query"
    assert any(e["type"] == "agent" and e["id"] == "Cite" for e in events)
    assert "elapsed_seconds" in report.to_dict()


def test_flask_routes_and_validation(monkeypatch):
    client = flask_app.app.test_client()

    res_home = client.get("/")
    assert res_home.status_code == 200
    assert b"AutoResearch" in res_home.data

    res_health = client.get("/health")
    assert res_health.status_code == 200
    assert res_health.get_json() == {"status": "ok"}

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert client.post("/run", json={"query": "ai"}).status_code == 503

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    assert client.post("/run", json={}).status_code == 400
    assert client.post("/run", json={"query": "   "}).status_code == 400
    assert client.post("/run", json={"query": "x" * 501}).status_code == 400

    monkeypatch.setattr(
        flask_app,
        "run_pipeline",
        lambda q, on_event=None: {
            "query": q,
            "elapsed_seconds": 0.1,
            "summary": "Ok",
            "facts": [],
            "sources": [],
            "confidence": 0.8,
        },
    )
    ok_res = client.post("/run", json={"query": "fusion"})
    assert ok_res.status_code == 200
    assert ok_res.get_json()["result"]["query"] == "fusion"

    stream_res = client.get("/run/stream?query=fusion")
    assert stream_res.status_code == 200
    assert "text/event-stream" in stream_res.content_type
    assert b'"type": "result"' in stream_res.data
