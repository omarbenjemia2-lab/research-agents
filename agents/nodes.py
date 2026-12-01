"""
Node logic, kept free of langgraph imports so it can be tested with plain dicts.
graph.py wires these together.
"""
import re
import time
from dataclasses import dataclass

from .schemas import Notes, Plan, Verdict

PLANNER = """You break a research question into 2 to 5 sub-questions that can be researched independently.
Each one gets a short keyword search query. Don't repeat the original question as a sub-question."""

RESEARCHER = """You extract facts from search results to answer a sub-question.
Only use what is in the sources. Each point must reference the source number it comes from.
If the sources don't help, return an empty list."""

WRITER = """You write a short research report (250-400 words) answering the question.
Use only the notes given. Cite with the bracketed source numbers, e.g. [2] or [1][3].
If some sub-questions could not be researched, say what is missing instead of guessing."""

JUDGE = """You review a research report against its question and the notes it was written from.
Score coverage and grounding from 1 to 5. List concrete issues the writer can fix.
passed = true only if both scores are 4 or more."""

CITATION = re.compile(r"\[(\d+)\]")


@dataclass
class Settings:
    max_subquestions: int = 5
    max_retries: int = 2
    backoff: float = 0.5
    max_revisions: int = 2


def _trace(node, start, **extra):
    return {"trace": [{"node": node, "ms": round(1000 * (time.perf_counter() - start)), **extra}]}


def collect_sources(findings: list[dict]) -> list[dict]:
    """Global, deduplicated source list. Citation [n] in the report = sources[n-1]."""
    seen, sources = {}, []
    for f in findings:
        for p in f.get("points", []):
            if p["url"] not in seen:
                seen[p["url"]] = len(sources) + 1
                sources.append({"title": p["title"], "url": p["url"]})
    return sources


def check_citations(report: str, n_sources: int) -> list[str]:
    cited = {int(c) for c in CITATION.findall(report)}
    issues = []
    bad = sorted(c for c in cited if not 1 <= c <= n_sources)
    if bad:
        issues.append(f"citations {bad} don't match any source (valid: 1-{n_sources})")
    if n_sources and not cited:
        issues.append("report has no citations")
    return issues


class Nodes:
    def __init__(self, llm, search, settings: Settings | None = None):
        self.llm = llm
        self.search = search
        self.s = settings or Settings()

    # --- plan -----------------------------------------------------------
    def plan(self, state):
        t = time.perf_counter()
        try:
            plan = self.llm.structured(PLANNER, state["question"], Plan)
            subs = [sq.model_dump() for sq in plan.subquestions][: self.s.max_subquestions]
        except Exception as e:
            subs = []
            err = f"planner failed: {e}"
        else:
            err = None

        if not subs:
            # degrade to a single worker on the full question instead of stopping
            subs = [{"question": state["question"], "search_query": state["question"]}]

        out = {"subquestions": subs, **_trace("plan", t, n=len(subs))}
        if err:
            out["errors"] = [err]
        return out

    def fan_out(self, state) -> list[dict]:
        return [{"question": sq["question"], "search_query": sq["search_query"]} for sq in state["subquestions"]]

    # --- research (runs once per sub-question, in parallel) ---------------
    def research(self, task):
        t = time.perf_counter()
        last_err = None
        for attempt in range(self.s.max_retries + 1):
            try:
                docs = self.search(task["search_query"])
                break
            except Exception as e:
                last_err = e
                if attempt < self.s.max_retries:
                    time.sleep(self.s.backoff * 2**attempt)
        else:
            return {
                "findings": [{**task, "status": "failed", "points": []}],
                "errors": [f"search failed for {task['search_query']!r}: {last_err}"],
                **_trace("research", t, status="failed", attempts=self.s.max_retries + 1),
            }

        if not docs:
            return {
                "findings": [{**task, "status": "empty", "points": []}],
                **_trace("research", t, status="empty"),
            }

        ctx = "\n\n".join(f"[{i + 1}] {d['title']}\n{d['text']}" for i, d in enumerate(docs))
        try:
            notes = self.llm.structured(RESEARCHER, f"Sub-question: {task['question']}\n\nSources:\n{ctx}", Notes)
        except Exception as e:
            return {
                "findings": [{**task, "status": "failed", "points": []}],
                "errors": [f"extraction failed for {task['question']!r}: {e}"],
                **_trace("research", t, status="failed"),
            }

        points = []
        for p in notes.points:
            if 1 <= p.source <= len(docs):  # drop points pointing to sources that don't exist
                d = docs[p.source - 1]
                points.append({"text": p.text, "title": d["title"], "url": d["url"]})

        return {
            "findings": [{**task, "status": "ok" if points else "empty", "points": points}],
            **_trace("research", t, status="ok", points=len(points)),
        }

    # --- write -----------------------------------------------------------
    def write(self, state):
        t = time.perf_counter()
        findings = state["findings"]
        sources = collect_sources(findings)
        idx = {s["url"]: i + 1 for i, s in enumerate(sources)}

        blocks, missing = [], []
        for f in findings:
            if not f["points"]:
                missing.append(f["question"])
                continue
            lines = "\n".join(f"- {p['text']} [{idx[p['url']]}]" for p in f["points"])
            blocks.append(f"Sub-question: {f['question']}\n{lines}")

        prompt = f"Question: {state['question']}\n\nNotes:\n" + ("\n\n".join(blocks) or "(none)")
        if missing:
            prompt += "\n\nCould not be researched:\n" + "\n".join(f"- {q}" for q in missing)
        if state.get("verdict") and state["verdict"]["issues"]:
            prompt += "\n\nYour previous draft:\n" + state["report"]
            prompt += "\n\nFix these issues:\n" + "\n".join(f"- {i}" for i in state["verdict"]["issues"])

        report = self.llm.text(WRITER, prompt)
        revision = state.get("revisions", -1) + 1
        return {"report": report, "sources": sources, "revisions": revision, **_trace("write", t, revision=revision)}

    # --- judge -----------------------------------------------------------
    def judge(self, state):
        t = time.perf_counter()
        rule_issues = check_citations(state["report"], len(state["sources"]))

        notes = "\n".join(p["text"] for f in state["findings"] for p in f["points"])
        try:
            v = self.llm.structured(
                JUDGE,
                f"Question: {state['question']}\n\nNotes:\n{notes}\n\nReport:\n{state['report']}",
                Verdict,
            ).model_dump()
        except Exception as e:
            # don't loop forever on a broken judge, accept the draft and record why
            v = {"coverage": 0, "grounding": 0, "issues": [], "passed": True}
            return {"verdict": v, "errors": [f"judge failed: {e}"], **_trace("judge", t, passed=None)}

        # cheap deterministic checks override the llm if they find something
        if rule_issues:
            v["issues"] = rule_issues + v["issues"]
            v["passed"] = False

        return {"verdict": v, **_trace("judge", t, passed=v["passed"], coverage=v["coverage"], grounding=v["grounding"])}

    def after_judge(self, state) -> str:
        if state["verdict"]["passed"] or state["revisions"] >= self.s.max_revisions:
            return "done"
        return "revise"
