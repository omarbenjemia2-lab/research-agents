# research-agents

Multi-agent research pipeline built with LangGraph. A planner splits a question into sub-questions, researchers run on each one in parallel against Wikipedia, a writer produces a cited report, and a judge sends it back for revision until it passes or the revision budget runs out.

```mermaid
flowchart LR
    START --> plan
    plan -- "Send() x N" --> r1[research]
    plan --> r2[research]
    plan --> r3[research]
    r1 --> write
    r2 --> write
    r3 --> write
    write --> judge
    judge -- "issues found" --> write
    judge -- "passed / budget used" --> END
```

## How it works

| node | what it does |
|---|---|
| `plan` | structured output (`Plan`): 2-5 independent sub-questions, each with a search query |
| `research` | one instance per sub-question via `Send`, runs in parallel. Searches Wikipedia, extracts points tied to a source number |
| `write` | merges all findings, builds a global deduplicated source list, writes a report with `[n]` citations |
| `judge` | LLM scores coverage and grounding (1-5) + deterministic citation check. Fails -> back to `write` with the issues |

Parallel results are merged with `operator.add` reducers on `findings`, `errors` and `trace`.

## Failure handling

The pipeline is designed to always return a report, even a partial one.

- **Search errors**: retried with exponential backoff, then the sub-question is marked `failed` and the run continues
- **Planner fails or returns nothing**: falls back to a single research task on the original question
- **Hallucinated sources**: points referencing a source index that doesn't exist are dropped before writing
- **Missing research**: the writer is told which sub-questions couldn't be researched and has to say so in the report
- **Bad citations**: `[n]` that doesn't map to a real source fails the judge regardless of what the LLM judge said
- **Judge crashes**: draft is accepted and the error is recorded, instead of looping
- **Infinite revision**: capped by `max_revisions`, plus a graph `recursion_limit`

`--fail-rate` wraps the search tool so it randomly throws, to check all of this on real runs.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=...
```

Works with any OpenAI-compatible endpoint (`OPENAI_BASE_URL`, `LLM_MODEL`). The model needs to support structured outputs.

## Usage

```bash
python scripts/run.py "How do mRNA vaccines differ from traditional vaccines?"
python scripts/run.py "..." --trace           # per-node timings
python scripts/run.py "..." --fail-rate 0.4   # flaky search
```

## Evals

`evals/questions.jsonl` has 10 questions. `scripts/eval.py` runs all of them and reports pass rate (first try and after revisions), average judge scores, revisions, failed sub-questions, latency and tokens.

```bash
python scripts/eval.py
python scripts/eval.py --fail-rate 0.3
python scripts/eval.py --max-revisions 0   # no judge loop, to see what it adds
```

### Results

<!-- paste the summaries printed by eval.py here -->

| setup | pass rate | pass first try | coverage | grounding | avg revisions | failed subq | p50 latency | avg tokens |
|---|---|---|---|---|---|---|---|---|

## Tests

```bash
pytest
```

Node logic lives in `agents/nodes.py` with no LangGraph import, so it's tested with a fake LLM and fake search tool. `tests/test_graph.py` runs the compiled graph with the same fakes.

## Limitations

- The judge is the same model as the writer, so it shares its blind spots. Scores are a signal, not ground truth.
- Wikipedia intros only, so questions needing recent or detailed information get shallow answers.
- No caching: re-running an eval calls the API again.
