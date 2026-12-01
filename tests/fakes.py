from agents.schemas import Notes, Plan, Point, SubQuestion, Verdict


class FakeLLM:
    def __init__(self, subquestions=2, reports=None, verdicts=None, fail_on=()):
        self.subquestions = subquestions
        self.reports = list(reports or ["Answer [1] and [2]."])
        self.verdicts = list(verdicts or [Verdict(coverage=5, grounding=5, issues=[], passed=True)])
        self.fail_on = set(fail_on)
        self.calls = []

    def structured(self, system, user, schema):
        self.calls.append(schema.__name__)
        if schema.__name__ in self.fail_on:
            raise ValueError("boom")
        if schema is Plan:
            return Plan(subquestions=[SubQuestion(question=f"sub {i}", search_query=f"q{i}") for i in range(self.subquestions)])
        if schema is Notes:
            return Notes(points=[Point(text="fact a", source=1), Point(text="fact b", source=2), Point(text="bogus", source=9)])
        if schema is Verdict:
            return self.verdicts.pop(0) if len(self.verdicts) > 1 else self.verdicts[0]
        raise AssertionError(schema)

    def text(self, system, user):
        self.calls.append("text")
        self.last_write_prompt = user
        return self.reports.pop(0) if len(self.reports) > 1 else self.reports[0]


def fake_search(query, **kw):
    return [
        {"title": f"{query} A", "url": f"https://x/{query}/a", "text": "..."},
        {"title": f"{query} B", "url": f"https://x/{query}/b", "text": "..."},
    ]


def failing_search(query, **kw):
    raise ConnectionError("down")


def simulate(nodes, question):
    """Runs the nodes in the same order as the graph, merging outputs like the reducers do.
    Lets the flow be tested without langgraph installed."""
    state = {"question": question, "findings": [], "errors": [], "trace": []}
    additive = {"findings", "errors", "trace"}

    def merge(update):
        for k, v in update.items():
            state[k] = state[k] + v if k in additive else v

    merge(nodes.plan(state))
    for task in nodes.fan_out(state):
        merge(nodes.research(task))
    while True:
        merge(nodes.write(state))
        merge(nodes.judge(state))
        if nodes.after_judge(state) == "done":
            return state
