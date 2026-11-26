#!/usr/bin/env python3
"""
LangChain agent engine for ReviewInsight AI - the PRIMARY agent.

Runs a true iterative tool-calling loop via LangChain's create_agent
(LangGraph-backed): the LLM decides which tool to call next from the
observations so far, and can call tools repeatedly before answering.
This replaces the plan-once baseline in src/agent/controller.py, which
remains available for comparison (see compare_agents.py at the repo root).

The domain tools are NOT reimplemented here: this engine wraps the same
ToolRegistry the baseline uses, so both engines execute identical tool
logic. Tool results flow back as observations; the structured
final_analysis is derived from the recorded tool outputs - never from
regex-parsing the LLM's prose (the final prose becomes `reasoning`).

The output schema matches the baseline engine exactly
({review_text, plan, tool_outputs, final_analysis}), so MemoryAwareAgent
consumers (API, dashboard, database pipeline) work with either engine.

The LLM is constructed lazily: importing this module and initializing the
agent require no API key and no network; only analyze() does.

Usage:
    from src.agent.react_agent import LangChainReviewAgent

    agent = LangChainReviewAgent()
    result = agent.analyze("Employee complains about mandatory overtime...")
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add src/ to path so `agent.*` imports resolve (same pattern as controller.py)
sys.path.append(str(Path(__file__).parent.parent))

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from agent.tools import ToolRegistry
from agent.controller import synthesize_final_analysis


REACT_SYSTEM_PROMPT_TEMPLATE = """You are an HR analyst agent that analyzes \
employee reviews using tools.

Your task: produce a structured assessment of the review - sentiment \
(1-5), key themes, retention risk (low/medium/high), and whether the \
complaint pattern is anomalous.

WORKFLOW (you decide based on the review content; skip tools you don't \
need):
1. retrieve_similar_reviews - find comparable reviews for context.
2. analyze_sentiment - analyze the review; pass the most relevant \
context excerpts you retrieved as context_reviews.
3. detect_anomaly - if the detected themes or sentiment warrant it, \
check whether the pattern is unusual, passing the themes and sentiment \
from the sentiment analysis.

Tools return JSON. Chain their outputs: feed themes/sentiment forward \
exactly as the tools reported them.
End with a short (2-4 sentence) summary of your findings as the final \
answer."""


class _RetrieveArgs(BaseModel):
    """Arguments for retrieve_similar_reviews."""
    query_text: str = Field(description="Text query to find similar reviews")
    k: int = Field(default=5, description="Number of similar reviews to return")


class _SentimentArgs(BaseModel):
    """Arguments for analyze_sentiment."""
    review_text: str = Field(description="Review text to analyze")
    context_reviews: Optional[List[str]] = Field(
        default=None,
        description=("Short excerpts of similar reviews retrieved in the "
                     "previous step, for richer analysis"),
    )


class _AnomalyArgs(BaseModel):
    """Arguments for detect_anomaly."""
    themes: List[str] = Field(description="Theme strings detected in the review")
    sentiment: int = Field(description="Detected sentiment score (1-5)")


class LangChainReviewAgent:
    """LangChain tool-calling agent over the shared ToolRegistry (primary)."""

    def __init__(self, vector_db=None, model: str = "gpt-4o-mini",
                 tool_registry: Optional[ToolRegistry] = None):
        """
        Initialize the agent (no API key needed; the LLM is built lazily).

        Args:
            vector_db: Optional vector database for retrieval
            model: OpenAI chat model to drive the loop
            tool_registry: Optional pre-built registry (a default one is
                created when omitted, mirroring the baseline engine)
        """
        self.tool_registry = tool_registry or ToolRegistry(vector_db=vector_db)
        self.model = model
        self._graph = None  # built on first analyze(), after lazy LLM init

    # ------------------------------------------------------------------
    # LangChain tool wrappers (thin: all logic stays in ToolRegistry)
    # ------------------------------------------------------------------

    def _build_tools(self) -> List[StructuredTool]:
        registry = self.tool_registry

        def _retrieve(query_text: str, k: int = 5) -> str:
            return json.dumps(registry.execute(
                "retrieve_similar_reviews", query_text=query_text, k=k))

        def _sentiment(review_text: str,
                       context_reviews: Optional[List[str]] = None) -> str:
            # The registry expects [{'review_id', 'text'}] dicts; accept the
            # plain excerpts the model passes and wrap them.
            ctx = ([{"text": c} for c in (context_reviews or [])] or None)
            return json.dumps(registry.execute(
                "analyze_sentiment", review_text=review_text,
                context_reviews=ctx))

        def _anomaly(themes: List[str], sentiment: int) -> str:
            return json.dumps(registry.execute(
                "detect_anomaly", themes=themes, sentiment=sentiment))

        return [
            StructuredTool.from_function(
                func=_retrieve,
                name="retrieve_similar_reviews",
                description=("Find reviews similar to the query text. Use "
                             "first, for context. Input: query text and k."),
                args_schema=_RetrieveArgs,
            ),
            StructuredTool.from_function(
                func=_sentiment,
                name="analyze_sentiment",
                description=("Analyze sentiment (1-5), themes, and retention "
                             "risk. Optionally pass context excerpts from "
                             "retrieval. Returns JSON."),
                args_schema=_SentimentArgs,
            ),
            StructuredTool.from_function(
                func=_anomaly,
                name="detect_anomaly",
                description=("Check whether the detected themes/sentiment "
                             "form an unusual pattern. Pass the themes and "
                             "sentiment exactly as analyze_sentiment "
                             "reported them. Returns JSON."),
                args_schema=_AnomalyArgs,
            ),
        ]

    # ------------------------------------------------------------------
    # Lazy LLM + graph construction
    # ------------------------------------------------------------------

    def _get_llm(self):
        """Build the chat model (first call only).

        Raises ImportError if the optional langchain-openai package is missing
        and RuntimeError if no API key is configured, with actionable messages
        for each.
        """
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as e:
            raise ImportError(
                "langchain-openai is required for the LangChain agent. "
                "Install it with: pip install -r requirements-optional.txt"
            ) from e

        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add "
                "your key, or export OPENAI_API_KEY."
            )
        return ChatOpenAI(model=self.model, temperature=0.3, api_key=api_key)

    def _get_graph(self):
        """Build the agent graph once, after a successful lazy LLM init."""
        if self._graph is None:
            self._graph = create_agent(
                model=self._get_llm(),
                tools=self._build_tools(),
                system_prompt=REACT_SYSTEM_PROMPT_TEMPLATE,
            )
        return self._graph

    # ------------------------------------------------------------------
    # Result mapping: LangChain message stream -> baseline result schema
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_tool_output(content: Any) -> Dict[str, Any]:
        """Parse a ToolMessage payload back into a dict."""
        if isinstance(content, list):
            # Some providers return content blocks; join the text parts.
            content = "".join(
                block.get('text', '') if isinstance(block, dict) else str(block)
                for block in content)
        try:
            parsed = json.loads(content)
            return parsed if isinstance(parsed, dict) else {"raw": parsed}
        except (TypeError, ValueError):
            return {"raw": content}

    @staticmethod
    def _message_text(msg: Any) -> str:
        """Extract the text part of an AIMessage as stripped str."""
        try:
            return (msg.text or "").strip()
        except (AttributeError, TypeError):
            return str(getattr(msg, 'content', '') or '').strip()

    def _map_messages(self, messages: List[Any]) -> Dict[str, Any]:
        """Map the agent's message stream to the baseline result schema."""
        plan_steps: List[Dict[str, Any]] = []
        tool_outputs: List[Dict[str, Any]] = []
        step_outputs: Dict[str, Dict[str, Any]] = {}
        reasoning = None
        final_text = None

        # tool_call_id -> tool name, for resolving ToolMessage authors
        call_names = {}
        for msg in messages:
            if isinstance(msg, AIMessage) and msg.tool_calls:
                for tc in msg.tool_calls:
                    call_names[tc['id']] = tc['name']
                    plan_steps.append(
                        {"tool": tc['name'], "params": tc.get('args', {})})
                    text = self._message_text(msg)
                    if text and reasoning is None:
                        reasoning = text
            elif isinstance(msg, ToolMessage):
                output = self._parse_tool_output(msg.content)
                name = getattr(msg, 'name', None) or call_names.get(
                    msg.tool_call_id, 'unknown_tool')
                tool_outputs.append({
                    "step": len(tool_outputs) + 1,
                    "tool": name,
                    "output": output,
                })
                step_outputs[name] = output
            elif isinstance(msg, AIMessage):
                text = self._message_text(msg)
                if text:
                    final_text = text

        return {
            "plan": {
                "reasoning": reasoning or "(no pre-tool reasoning)",
                "steps": plan_steps,
            },
            "tool_outputs": tool_outputs,
            "final_analysis": synthesize_final_analysis(
                step_outputs, reasoning=final_text or reasoning),
        }

    # ------------------------------------------------------------------
    # Public API (mirrors the baseline engine)
    # ------------------------------------------------------------------

    def analyze(self, review_text: str) -> Dict[str, Any]:
        """
        Full agentic analysis: iterative tool-calling loop -> synthesis.

        Args:
            review_text: Review to analyze

        Returns:
            Complete analysis results (same schema as the baseline engine)
        """
        print(f"\n{'='*60}")
        print("AGENTIC ANALYSIS (LangChain)")
        print(f"{'='*60}")
        print(f"Review: {review_text[:100]}{'...' if len(review_text) > 100 else ''}")

        messages = [HumanMessage(
            content=f"Analyze this employee review:\n\n\"{review_text}\"")]

        try:
            graph = self._get_graph()  # lazy: builds LLM + graph on first call
            result = graph.invoke({"messages": messages})
        except (ImportError, RuntimeError):
            # Missing-dependency / missing-key errors: propagate with their
            # actionable messages (raised by _get_llm before this point).
            raise
        except Exception as e:
            print(f"  ⚠️ Agent run failed: {type(e).__name__}")
            empty = synthesize_final_analysis({}, reasoning="Agent run failed")
            return {
                "review_text": review_text,
                "plan": {"reasoning": f"Agent run failed: {type(e).__name__}",
                         "steps": []},
                "tool_outputs": [],
                "final_analysis": empty,
                "error": str(e),
                "agent_type": "langchain",
            }

        mapped = self._map_messages(result.get("messages", []))
        results = {"review_text": review_text, "agent_type": "langchain",
                   **mapped}

        print(f"Plan: {len(results['plan']['steps'])} tool call(s)")
        print("\n✅ Analysis complete")
        print(f"{'='*60}\n")
        return results


def analyze_review_agentic(review_text: str, vector_db=None) -> Dict[str, Any]:
    """
    Analyze a review with the primary LangChain engine.

    Args:
        review_text: Review to analyze
        vector_db: Optional vector database

    Returns:
        Analysis results
    """
    agent = LangChainReviewAgent(vector_db=vector_db)
    return agent.analyze(review_text)


# Example usage
if __name__ == '__main__':
    test_review = """
    The benefits are decent and the pay is okay, but the mandatory overtime
    every single week is killing my work-life balance. Management doesn't
    communicate schedule changes until the last minute. During peak season
    it's even worse - 60 hour weeks are common.
    """

    print("Testing LangChainReviewAgent (primary engine):")
    result = analyze_review_agentic(test_review)

    print("\nFinal Analysis:")
    print(json.dumps(result['final_analysis'], indent=2))
