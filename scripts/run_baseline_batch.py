#!/usr/bin/env python3
"""
Run the plan-once baseline engine (src/agent/controller.py) over the full
local review corpus — the comparison counterpart to run_agent_batch.py
(which runs the LangChain loop). Every review makes REAL OpenAI API calls
(plan + sentiment tool + synthesis, about 3 per review).

Retrieval runs against the same local corpus by default, exactly as in
run_agent_batch.py, so both engine batches are comparable.

Usage:
    .venv/bin/python scripts/run_baseline_batch.py             # all reviews
    .venv/bin/python scripts/run_baseline_batch.py --limit 2   # smoke batch
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / 'src'))
sys.path.insert(0, str(REPO_ROOT))

from agent.controller import analyze_review_agentic  # noqa: E402,F401
from src.agent.embeddings import get_vector_store  # noqa: E402


def load_jsonl(path: Path):
    with open(path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser(
        description='Batch-run the plan-once baseline over the local corpus'
    )
    parser.add_argument('--input', default='data_local/processed/reviews_final.jsonl',
                        help='Reviews JSONL to analyze (default: local corpus)')
    parser.add_argument('--retrieval-corpus',
                        default='data_local/processed/reviews_final.jsonl',
                        help='Corpus backing retrieve_similar_reviews')
    parser.add_argument('--output', default='data_local/analysis/baseline_batch_results.jsonl',
                        help='Output JSONL (append mode; resume-safe)')
    parser.add_argument('--limit', type=int, default=None,
                        help='Only process the first N unprocessed reviews')
    parser.add_argument('--sleep-every', type=int, default=10,
                        help='Pause 1s every N reviews (rate limiting)')
    args = parser.parse_args()

    reviews_path = REPO_ROOT / args.input
    retrieval_path = REPO_ROOT / args.retrieval_corpus
    output_path = REPO_ROOT / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Seed the retrieval store BEFORE any agent runs (same module object the
    # shared ToolRegistry uses lazily) — identical to run_agent_batch.py.
    store = get_vector_store(reviews_path=retrieval_path)
    backend = 'sentence-transformers' if store._st_model is not None else 'tfidf'
    print(f"Retrieval corpus: {retrieval_path.name} "
          f"({len(store.reviews)} reviews, backend: {backend})", flush=True)

    reviews = load_jsonl(reviews_path)
    done = set()
    if output_path.exists():
        for r in load_jsonl(output_path):
            if not r.get('processing_error'):
                done.add(r['review_id'])
    todo = [r for r in reviews if r['review_id'] not in done]
    if args.limit:
        todo = todo[:args.limit]

    print(f"Corpus: {len(reviews)} reviews | already done: {len(done)} "
          f"| to process: {len(todo)}", flush=True)
    if not todo:
        print("Nothing to do.")
        return

    started = datetime.now(timezone.utc).isoformat()
    failed = 0
    t_all = time.time()

    for i, review in enumerate(todo):
        t0 = time.time()
        entry = {
            'review_id': review['review_id'],
            'source': review.get('source'),
            'model': None,
            'latency_s': None,
            'n_tool_calls': None,
            'processing_error': False,
            'error': None,
            'result': None,
            'processed_at': datetime.now(timezone.utc).isoformat(),
        }
        try:
            result = analyze_review_agentic(review['text'])
            entry['latency_s'] = round(time.time() - t0, 2)
            entry['n_tool_calls'] = len(result.get('plan', {}).get('steps', []))
            entry['result'] = result
        except Exception as e:  # noqa: BLE001 - keep the batch alive
            entry['processing_error'] = True
            entry['error'] = f"{type(e).__name__}: {e}"
            failed += 1

        with open(output_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

        status = 'ERR' if entry['processing_error'] else 'ok'
        print(f"[{i + 1}/{len(todo)}] {entry['review_id']} {status} "
              f"latency={entry['latency_s']}s tools={entry['n_tool_calls']}",
              flush=True)

        if (i + 1) % args.sleep_every == 0:
            time.sleep(1)

    elapsed = time.time() - t_all
    n_ok = len(todo) - failed
    report = {
        'started_at': started,
        'finished_at': datetime.now(timezone.utc).isoformat(),
        'input_path': str(reviews_path),
        'retrieval_corpus': str(retrieval_path),
        'output_path': str(output_path),
        'corpus_reviews': len(reviews),
        'already_done_before_run': len(done),
        'processed_this_run': len(todo),
        'succeeded': n_ok,
        'failed': failed,
        'success_rate': round(n_ok / len(todo) * 100, 1) if todo else None,
        'avg_latency_s': None,
        'elapsed_s': round(elapsed, 1),
    }
    latencies = []
    for r in load_jsonl(output_path):
        if r.get('latency_s') is not None:
            latencies.append(r['latency_s'])
    if latencies:
        report['avg_latency_s'] = round(sum(latencies) / len(latencies), 2)

    report_path = output_path.parent / (output_path.stem + '_report.json')
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Done: {n_ok}/{len(todo)} succeeded, {failed} failed "
          f"| avg latency {report['avg_latency_s']}s "
          f"| elapsed {report['elapsed_s']}s")
    print(f"Results: {output_path}")
    print(f"Report:  {report_path}")


if __name__ == '__main__':
    main()
