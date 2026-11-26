#!/usr/bin/env python3
"""
Compare the two agent engines on the same reviews.

Primary:    LangChain tool-calling loop  (src/agent/react_agent.py)
Baseline:   plan-once sequential engine  (src/agent/controller.py)

Both engines share the same ToolRegistry and the same output schema, so the
comparison isolates the orchestration strategy: iterative loop vs single
planning call. Compares latency, error rate, and tool-call behavior.

NOTE: every review analyzed makes REAL OpenAI API calls (several per review
for the loop engine). Token figures are a rough word-count estimate, not
API accounting.

Usage:
    python compare_agents.py --reviews data/labeled/silver_standard.jsonl --samples 10
"""

import argparse
import json
import time
import sys
from importlib.util import find_spec
from pathlib import Path

sys.path.append(str(Path(__file__).parent / 'src'))
sys.path.append(str(Path(__file__).parent))


def load_reviews(path, limit):
    reviews = []
    with open(path, 'r') as f:
        for line in f:
            if line.strip():
                data = json.loads(line)
                reviews.append(data.get('text', data.get('review', '')))
    return reviews[:limit]


def run_engine(label, agent, reviews):
    """Run one engine over the reviews; return per-engine summary + outputs."""
    print(f"\n{'='*70}")
    print(f"Engine: {label}")
    print(f"{'='*70}")

    latencies, outputs, errors = [], [], 0
    for i, review in enumerate(reviews):
        print(f"\n[{i+1}/{len(reviews)}] Analyzing...")
        try:
            start = time.time()
            result = agent.analyze(review)
            latencies.append(time.time() - start)
            outputs.append(result)
            n_calls = len(result.get('plan', {}).get('steps', []))
            print(f"  ✓ Latency: {latencies[-1]:.2f}s | tool calls: {n_calls}")
        except (ImportError, RuntimeError) as e:
            print(f"  ✗ Unavailable: {e}")
            return None
        except Exception as e:
            errors += 1
            outputs.append({"error": str(e)})
            print(f"  ✗ Error: {e}")

    # Token figures are a ROUGH word-count estimate (words x 1.3), not real
    # API token accounting. Do not cite as measured cost.
    est_input = sum(len(r.split()) for r in reviews) * 1.3
    est_output = sum(len(str(o.get('final_analysis', o)).split())
                     for o in outputs) * 1.3

    return {
        'avg_latency': (sum(latencies) / len(latencies)) if latencies else 0,
        'est_tokens_total': est_input + est_output,
        'error_rate': errors / len(reviews),
        'success_rate': (len(reviews) - errors) / len(reviews),
        'avg_tool_calls_per_review': (
            sum(len(o.get('plan', {}).get('steps', [])) for o in outputs)
            / len(outputs)) if outputs else 0,
        'outputs': outputs,
    }


def main():
    parser = argparse.ArgumentParser(description="Compare agent engines")
    parser.add_argument('--reviews', type=str,
                        default='data/labeled/silver_standard.jsonl',
                        help='Path to reviews JSONL')
    parser.add_argument('--samples', type=int, default=10,
                        help='Number of reviews to test')
    parser.add_argument('--output', type=str,
                        default='data_local/evaluation/agent_comparison.json',
                        help='Output path (default under data_local/, gitignored)')

    args = parser.parse_args()

    reviews = load_reviews(args.reviews, args.samples)

    print(f"\n{'='*70}")
    print("AGENT COMPARISON: LangChain loop (primary) vs plan-once (baseline)")
    print(f"{'='*70}")
    print(f"Reviews: {len(reviews)}")
    print(f"Output: {args.output}\n")

    # Import engines (both from src/agent; langchain is optional)
    engines = {}
    try:
        from agent.controller import ReviewAgent
        engines['plan-once-baseline'] = ReviewAgent()
        print("✅ Baseline plan-once engine ready")
    except Exception as e:
        print(f"⚠️  Baseline engine unavailable: {e}")

    if find_spec("langchain"):
        try:
            from agent.react_agent import LangChainReviewAgent
            engines['langchain-primary'] = LangChainReviewAgent()
            print("✅ Primary LangChain engine ready")
        except Exception as e:
            print(f"⚠️  Primary engine initialization failed: {e}")
    else:
        print("⚠️  langchain not installed — primary engine skipped "
              "(pip install -r requirements-optional.txt)")

    if not engines:
        print("\n❌ No engines available for comparison")
        return

    results = {
        'num_reviews': len(reviews),
        'timestamp': time.strftime('%Y%m%d_%H%M%S'),
        'agents': {label: run_engine(label, agent, reviews)
                   for label, agent in engines.items()},
    }

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_path}")

    # Comparison table
    if len(results['agents']) > 1:
        labels = list(results['agents'])
        widths = max(len(label) for label in labels)
        print(f"\n{'Metric':<28} {labels[0]:<{widths}} {labels[1]:<{widths}}")
        print('-' * (30 + 2 * widths))
        for metric, fmt, scale in [
                ('avg_latency', '{:.2f}s', 1),
                ('avg_tool_calls_per_review', '{:.1f}', 1),
                ('est_tokens_total', '{:.0f}', 1),
                ('success_rate', '{:.1f}%', 100)]:
            row = [results['agents'][label][metric] * scale for label in labels]
            print(f"{metric:<28} " +
                  " ".join(fmt.format(v) for v in row))


if __name__ == '__main__':
    main()
