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
    coverage: int = Field(ge=1, le=5, description="does the report answer every part of the question")
    grounding: int = Field(ge=1, le=5, description="is every claim backed by a cited source")
    issues: list[str] = Field(default_factory=list, description="concrete problems to fix, empty if none")
    passed: bool
