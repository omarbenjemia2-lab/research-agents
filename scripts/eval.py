"""
Runs the pipeline on every question in evals/questions.jsonl and aggregates the results.

    python scripts/eval.py
    python scripts/eval.py --fail-rate 0.3   # same thing with flaky search
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.graph import run
from agents.llm import LLM
from agents.nodes import Settings
from agents.tools import flaky, wikipedia_search

p = argparse.ArgumentParser()
p.add_argument("--questions", default="evals/questions.jsonl")
p.add_argument("--model", default=None)
p.add_argument("--fail-rate", type=float, default=0.0)
p.add_argument("--max-revisions", type=int, default=2)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default="runs")
args = p.parse_args()

questions = [json.loads(l)["question"] for l in open(args.questions, encoding="utf-8") if l.strip()]
search = flaky(wikipedia_search, args.fail_rate, seed=args.seed) if args.fail_rate else wikipedia_search

rows = []
for i, q in enumerate(questions, 1):
    llm = LLM(args.model)
    t0 = time.perf_counter()
    try:
        out = run(q, llm, search, Settings(max_revisions=args.max_revisions))
        crashed = None
    except Exception as e:  # the pipeline is supposed to never crash, count it if it does
        out, crashed = {}, repr(e)
    elapsed = time.perf_counter() - t0

    findings = out.get("findings", [])
    v = out.get("verdict", {})
    row = {
        "question": q,
        "crashed": crashed,
        "passed_first_try": bool(v) and out.get("revisions") == 0 and v.get("passed"),
        "passed": v.get("passed", False),
        "coverage": v.get("coverage"),
        "grounding": v.get("grounding"),
        "revisions": out.get("revisions"),
        "subquestions": len(findings),
        "failed_subquestions": sum(f["status"] == "failed" for f in findings),
        "seconds": round(elapsed, 1),
        "tokens": llm.usage["prompt_tokens"] + llm.usage["completion_tokens"],
        "report": out.get("report"),
        "errors": out.get("errors", []),
    }
    rows.append(row)
    print(f"[{i}/{len(questions)}] passed={row['passed']} rev={row['revisions']} {row['seconds']}s  {q[:60]}")

ok = [r for r in rows if not r["crashed"]]
scored = [r for r in ok if r["coverage"]]


def mean(xs):
    return round(statistics.mean(xs), 2) if xs else None


summary = {
    "questions": len(rows),
    "crashes": len(rows) - len(ok),
    "pass_rate": mean([r["passed"] for r in ok]),
    "pass_rate_first_try": mean([r["passed_first_try"] for r in ok]),
    "avg_coverage": mean([r["coverage"] for r in scored]),
    "avg_grounding": mean([r["grounding"] for r in scored]),
    "avg_revisions": mean([r["revisions"] for r in ok]),
    "failed_subquestions": sum(r["failed_subquestions"] for r in ok),
    "total_subquestions": sum(r["subquestions"] for r in ok),
    "p50_seconds": round(statistics.median([r["seconds"] for r in ok]), 1) if ok else None,
    "avg_tokens": mean([r["tokens"] for r in ok]),
}
print("\n" + json.dumps(summary, indent=1))

Path(args.out).mkdir(exist_ok=True)
name = f"eval_fail{args.fail_rate}_rev{args.max_revisions}.json"
with open(Path(args.out) / name, "w", encoding="utf-8") as f:
    json.dump({"args": vars(args), "summary": summary, "rows": rows}, f, indent=1)
print(f"saved to {Path(args.out) / name}")
