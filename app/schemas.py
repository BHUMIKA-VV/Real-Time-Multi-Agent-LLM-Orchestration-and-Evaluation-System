from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(min_length=3)


class PromptReviewRequest(BaseModel):
    decision: str
    reviewer_note: str = ""


class ApiError(BaseModel):
    error_code: str
    message: str
    job_id: str | None = None
