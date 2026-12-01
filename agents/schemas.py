from pydantic import BaseModel, Field


class SubQuestion(BaseModel):
    question: str
    search_query: str = Field(description="short keyword query for a search engine")


class Plan(BaseModel):
    subquestions: list[SubQuestion] = Field(description="2 to 5 independent sub-questions")


class Point(BaseModel):
    text: str
    source: int = Field(description="index of the source this point comes from, starting at 1")


class Notes(BaseModel):
    points: list[Point]


class Verdict(BaseModel):
    # no defaults or min/max here: OpenAI strict structured outputs reject some of them
    coverage: int = Field(description="1 to 5: does the report answer every part of the question")
    grounding: int = Field(description="1 to 5: is every claim backed by a cited source")
    issues: list[str] = Field(description="concrete problems to fix, empty list if none")
    passed: bool
