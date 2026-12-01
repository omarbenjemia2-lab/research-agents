import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .nodes import Nodes, Settings


class State(TypedDict, total=False):
    question: str
    subquestions: list[dict]
    # filled by parallel workers, the reducer concatenates their outputs
    findings: Annotated[list[dict], operator.add]
    errors: Annotated[list[str], operator.add]
    trace: Annotated[list[dict], operator.add]
    report: str
    sources: list[dict]
    verdict: dict
    revisions: int


def build_graph(llm, search, settings: Settings | None = None):
    n = Nodes(llm, search, settings)

    g = StateGraph(State)
    g.add_node("plan", n.plan)
    g.add_node("research", n.research)
    g.add_node("write", n.write)
    g.add_node("judge", n.judge)

    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", lambda s: [Send("research", t) for t in n.fan_out(s)], ["research"])
    g.add_edge("research", "write")  # waits for every research branch to finish
    g.add_edge("write", "judge")
    g.add_conditional_edges("judge", n.after_judge, {"revise": "write", "done": END})

    return g.compile()


def run(question: str, llm, search, settings: Settings | None = None) -> dict:
    graph = build_graph(llm, search, settings)
    return graph.invoke({"question": question, "findings": [], "errors": [], "trace": []}, {"recursion_limit": 30})
