from pydantic import BaseModel, field_validator
from typing import Optional

class CommentIn(BaseModel):
    comment_id: str
    post_id: str
    author: str
    content: str
    platform: Optional[str] = None
    created_at: Optional[str] = None

    @field_validator("content")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("content is blank")  # → 422
        return v