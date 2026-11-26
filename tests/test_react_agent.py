"""Primary-engine tests (offline): the LangChain tool-calling loop.

These tests run the REAL agent graph (langchain create_agent) with a
scripted fake chat model and a stubbed sentiment tool, so the loop,
tool dispatch through ToolRegistry, ToolMessage parse-back, and the
baseline-schema mapping are all exercised without a network or API key.
"""

from typing import Any, List

import pytest

langchain = pytest.importorskip("langchain")

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent.tools import AnalyzeSentimentTool, ToolRegistry
from agent.controller import synthesize_final_analysis
from agent.react_agent import LangChainReviewAgent


# =============================================================================
# Offline fake chat model: scripted AIMessages, records bound tools
# =============================================================================


class ScriptedToolCallingModel(BaseChatModel):
    """Emits queued AIMessages in order; records tools passed to bind_tools."""

    responses: Any = []
    bound_tool_names: List[str] = []
    idx: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-tool-calling"

    def bind_tools(self, tools, **kwargs):
        self.bound_tool_names = [t.name for t in tools]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.idx >= len(self.responses):
            # Loop guard: the script ran dry -> emit a no-tool-call final
            # message so the agent loop terminates.
            self.responses = list(self.responses) + [
                AIMessage("I have enough information to summarize.")]
        message = self.responses[self.idx]
        self.idx += 1
        return ChatResult(generations=[ChatGeneration(message=message)])


# =============================================================================
# Stubbed sentiment tool: fixed values, no LLM, so real downstream logic
# (anomaly rules, schema mapping) is assertable
# =============================================================================


class StubSentiment(AnalyzeSentimentTool):
    """Overrides execute() to skip the LLM call and return fixed values."""

    def execute(self, review_text, context_reviews=None, **kwargs):
        return {
            "tool": "analyze_sentiment",
            "sentiment": 2,
            "themes": ["safety", "overtime"],
            "retention_risk": "high",
            "context_used": len(context_reviews or []),
        }


def make_engine():
    """Engine over a stubbed registry (real retrieval + anomaly tools)."""
    registry = ToolRegistry()
    registry.tools["analyze_sentiment"] = StubSentiment()
    return LangChainReviewAgent(tool_registry=registry)


def make_model(*responses):
    model = ScriptedToolCallingModel(responses=list(responses))
    return model


def tool_call(name, args, call_id):
    return AIMessage("", tool_calls=[{
        "name": name, "args": args, "id": call_id, "type": "tool_call",
    }])


# =============================================================================
# Tests
# =============================================================================


def test_engine_constructs_without_key(monkeypatch):
    """Initializing the primary engine needs no API key (lazy LLM)."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    engine = make_engine()
    assert engine.model == "gpt-4o-mini"
    assert set(engine.tool_registry.tools) == {
        "retrieve_similar_reviews", "analyze_sentiment", "detect_anomaly"}
    assert engine._graph is None  # graph built lazily on first analyze()


def test_get_llm_missing_key_raises_actionable(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    engine = make_engine()
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY is not set"):
        engine._get_llm()


def test_full_loop_maps_to_baseline_schema(monkeypatch):
    """Retrieve -> sentiment -> anomaly -> final: schema + real tool logic."""
    engine = make_engine()
    model = make_model(
        tool_call("retrieve_similar_reviews",
                  {"query_text": "mandatory overtime every week", "k": 3},
                  "call_retrieve"),
        tool_call("analyze_sentiment",
                  {"review_text": "mandatory overtime, broken AC, no notice",
                   "context_reviews": ["similar review about overtime"]},
                  "call_sentiment"),
        tool_call("detect_anomaly",
                  {"themes": ["safety", "overtime"], "sentiment": 2},
                  "call_anomaly"),
        AIMessage("Summary: the review is negative, with safety and overtime "
                  "themes; retention risk is high."),
    )
    monkeypatch.setattr(engine, "_get_llm", lambda: model)

    result = engine.analyze("mandatory overtime every week, safety issues")

    # The agent really looped: bind_tools saw the registry tools.
    assert model.bound_tool_names == [
        "retrieve_similar_reviews", "analyze_sentiment", "detect_anomaly"]

    # plan: one entry per tool call, in call order
    steps = result["plan"]["steps"]
    assert [s["tool"] for s in steps] == [
        "retrieve_similar_reviews", "analyze_sentiment", "detect_anomaly"]
    assert steps[0]["params"]["query_text"] == "mandatory overtime every week"

    # tool_outputs: parsed JSON observations, one per call
    outputs = result["tool_outputs"]
    assert [o["tool"] for o in outputs] == [
        "retrieve_similar_reviews", "analyze_sentiment", "detect_anomaly"]
    assert outputs[1]["output"]["sentiment"] == 2
    assert outputs[1]["output"]["context_used"] == 1  # wrapper passed context through
    assert outputs[2]["output"]["is_anomalous"] is True  # real anomaly rules ran
    assert outputs[2]["output"]["critical_combinations"]

    # final_analysis: built from observations, not the LLM's prose
    fa = result["final_analysis"]
    assert fa["sentiment"] == 2
    assert fa["themes"] == ["safety", "overtime"]
    assert fa["retention_risk"] == "high"
    assert fa["is_anomalous"] is True
    assert fa["anomaly_details"]["critical_combinations"]
    assert "negative" in fa["reasoning"]  # final AI text became reasoning
    assert result["agent_type"] == "langchain"


def test_schema_parity_with_baseline_engine(monkeypatch):
    """final_analysis built by the shared helper matches the baseline schema."""
    step_outputs = {
        "analyze_sentiment": {"sentiment": 2, "themes": ["safety", "overtime"],
                              "retention_risk": "high"},
        "detect_anomaly": {"is_anomalous": True,
                           "critical_combinations": ["safety combo"],
                           "rare_themes": None},
    }
    fa = synthesize_final_analysis(step_outputs, reasoning="r")
    assert set(fa) >= {
        "sentiment", "themes", "retention_risk", "is_anomalous",
        "anomaly_reason", "reasoning"}
    # anomaly_details appears exactly when critical_combinations exist
    assert "anomaly_details" in fa
    assert fa["sentiment"] == 2
    assert fa["themes"] == ["safety", "overtime"]
    assert fa["retention_risk"] == "high"
    assert fa["is_anomalous"] is True
    assert fa["anomaly_details"]["critical_combinations"] == ["safety combo"]


def test_run_failure_returns_degraded_result(monkeypatch):
    """A mid-loop failure yields the full schema with an error note, not a raise."""
    engine = make_engine()

    def boom(*args, **kwargs):
        raise ValueError("simulated graph failure")

    monkeypatch.setattr(engine, "_get_graph", boom)
    result = engine.analyze("some review text")
    assert result["error"]
    assert result["plan"]["steps"] == []
    assert result["tool_outputs"] == []
    assert result["final_analysis"]["sentiment"] is None
    assert result["final_analysis"]["reasoning"] == "Agent run failed"


def test_memory_agent_selects_engines(monkeypatch):
    """MemoryAwareAgent picks the langchain engine and honors engine='baseline'."""
    from agent.memory import MemoryAwareAgent

    agent = MemoryAwareAgent()
    assert agent.engine == "langchain"

    baseline = MemoryAwareAgent(engine="baseline")
    assert baseline.engine == "baseline"
    assert hasattr(baseline._agent, "plan")  # baseline ReviewAgent API
    with pytest.raises(ValueError):
        MemoryAwareAgent(engine="nonsense")
