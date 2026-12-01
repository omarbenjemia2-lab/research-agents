import pytest

pytest.importorskip("langgraph")

from agents.graph import run  # noqa: E402
from agents.nodes import Settings  # noqa: E402
from agents.schemas import Verdict  # noqa: E402

from .fakes import FakeLLM, fake_search  # noqa: E402


def test_graph_fans_out_and_merges():
    out = run("why?", FakeLLM(subquestions=4), fake_search, Settings(backoff=0))
    assert len(out["findings"]) == 4
    assert {f["question"] for f in out["findings"]} == {"sub 0", "sub 1", "sub 2", "sub 3"}
    assert out["verdict"]["passed"]
    nodes = [t["node"] for t in out["trace"]]
    assert nodes.count("research") == 4
    assert nodes[-2:] == ["write", "judge"]


def test_graph_revision_loop():
    llm = FakeLLM(
        reports=["draft [1]", "final [1][2]"],
        verdicts=[Verdict(coverage=2, grounding=2, issues=["x"], passed=False), Verdict(coverage=5, grounding=5, issues=[], passed=True)],
    )
    out = run("why?", llm, fake_search, Settings(backoff=0))
    assert out["report"] == "final [1][2]"
    assert out["revisions"] == 1
