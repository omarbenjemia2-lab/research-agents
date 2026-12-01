import pytest

from agents.nodes import Nodes, Settings, check_citations, collect_sources
from agents.schemas import Verdict
from agents.tools import flaky

from .fakes import FakeLLM, failing_search, fake_search, simulate

FAST = Settings(backoff=0)


def test_happy_path():
    llm = FakeLLM(subquestions=3)
    out = simulate(Nodes(llm, fake_search, FAST), "why?")

    assert len(out["findings"]) == 3
    assert all(f["status"] == "ok" for f in out["findings"])
    assert len(out["sources"]) == 6  # 2 per sub-question, all distinct
    assert out["verdict"]["passed"]
    assert out["revisions"] == 0
    assert out["errors"] == []


def test_points_with_unknown_source_are_dropped():
    out = Nodes(FakeLLM(), fake_search, FAST).research({"question": "x", "search_query": "q"})
    texts = [p["text"] for p in out["findings"][0]["points"]]
    assert texts == ["fact a", "fact b"]


def test_planner_failure_falls_back_to_single_task():
    n = Nodes(FakeLLM(fail_on={"Plan"}), fake_search, FAST)
    out = n.plan({"question": "the question"})
    assert out["subquestions"] == [{"question": "the question", "search_query": "the question"}]
    assert "planner failed" in out["errors"][0]


def test_search_failure_is_retried_then_recorded():
    calls = []

    def search(q, **kw):
        calls.append(q)
        raise ConnectionError("down")

    out = Nodes(FakeLLM(), search, Settings(max_retries=2, backoff=0)).research({"question": "x", "search_query": "q"})
    assert len(calls) == 3
    assert out["findings"][0]["status"] == "failed"
    assert "search failed" in out["errors"][0]


def test_search_recovers_after_transient_error():
    attempts = {"n": 0}

    def search(q, **kw):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise TimeoutError()
        return fake_search(q)

    out = Nodes(FakeLLM(), search, FAST).research({"question": "x", "search_query": "q"})
    assert out["findings"][0]["status"] == "ok"
    assert "errors" not in out


def test_all_research_failed_still_produces_report():
    llm = FakeLLM(reports=["I could not find information on this."])
    out = simulate(Nodes(llm, failing_search, FAST), "why?")
    assert all(f["status"] == "failed" for f in out["findings"])
    assert out["sources"] == []
    assert "Could not be researched" in llm.last_write_prompt
    assert len(out["errors"]) == 2


def test_judge_rejection_triggers_revision_with_feedback():
    llm = FakeLLM(
        reports=["draft [1]", "better [1][2]"],
        verdicts=[
            Verdict(coverage=2, grounding=4, issues=["misses part b"], passed=False),
            Verdict(coverage=5, grounding=5, issues=[], passed=True),
        ],
    )
    out = simulate(Nodes(llm, fake_search, FAST), "why?")
    assert out["revisions"] == 1
    assert out["report"] == "better [1][2]"
    assert "misses part b" in llm.last_write_prompt
    assert "draft [1]" in llm.last_write_prompt


def test_revision_loop_is_bounded():
    llm = FakeLLM(verdicts=[Verdict(coverage=1, grounding=1, issues=["bad"], passed=False)])
    out = simulate(Nodes(llm, fake_search, Settings(backoff=0, max_revisions=2)), "why?")
    assert out["revisions"] == 2
    assert llm.calls.count("text") == 3
    assert not out["verdict"]["passed"]


def test_bad_citation_overrides_llm_judge():
    llm = FakeLLM(reports=["claim [7]"], verdicts=[Verdict(coverage=5, grounding=5, issues=[], passed=True)])
    out = simulate(Nodes(llm, fake_search, Settings(backoff=0, max_revisions=0)), "why?")
    assert not out["verdict"]["passed"]
    assert "don't match any source" in out["verdict"]["issues"][0]


def test_judge_crash_does_not_loop():
    llm = FakeLLM(fail_on={"Verdict"})
    out = simulate(Nodes(llm, fake_search, FAST), "why?")
    assert out["revisions"] == 0
    assert any("judge failed" in e for e in out["errors"])


def test_collect_sources_dedupes_across_findings():
    p = {"text": "t", "title": "A", "url": "u1"}
    findings = [{"points": [p]}, {"points": [p, {**p, "url": "u2"}]}]
    assert [s["url"] for s in collect_sources(findings)] == ["u1", "u2"]


@pytest.mark.parametrize(
    "report,n,expected",
    [("a [1] b [2]", 2, 0), ("a [3]", 2, 1), ("no cites", 2, 1), ("no cites", 0, 0)],
)
def test_check_citations(report, n, expected):
    assert len(check_citations(report, n)) == expected


def test_flaky_wrapper_is_deterministic_with_seed():
    def ok(q):
        return [q]

    def outcomes(seed):
        f = flaky(ok, 0.5, seed=seed)
        res = []
        for i in range(20):
            try:
                f(str(i))
                res.append(1)
            except ConnectionError:
                res.append(0)
        return res

    assert outcomes(1) == outcomes(1)
    assert 0 < sum(outcomes(1)) < 20
