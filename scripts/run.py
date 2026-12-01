"""
    python scripts/run.py "How did the printing press change science in Europe?"
    python scripts/run.py "..." --fail-rate 0.4      # inject search failures
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.graph import run
from agents.llm import LLM
from agents.nodes import Settings
from agents.tools import flaky, wikipedia_search

p = argparse.ArgumentParser()
p.add_argument("question")
p.add_argument("--model", default=None)
p.add_argument("--fail-rate", type=float, default=0.0)
p.add_argument("--max-revisions", type=int, default=2)
p.add_argument("--trace", action="store_true", help="print the node trace")
args = p.parse_args()

llm = LLM(args.model)
search = flaky(wikipedia_search, args.fail_rate) if args.fail_rate else wikipedia_search
out = run(args.question, llm, search, Settings(max_revisions=args.max_revisions))

print(out["report"])
print("\nSources:")
for i, s in enumerate(out["sources"], 1):
    print(f"  [{i}] {s['title']} - {s['url']}")

v = out["verdict"]
print(f"\njudge: coverage={v['coverage']} grounding={v['grounding']} passed={v['passed']} revisions={out['revisions']}")
if out["errors"]:
    print("errors:")
    for e in out["errors"]:
        print("  -", e)
print("tokens:", dict(llm.usage))

if args.trace:
    print(json.dumps(out["trace"], indent=1))
