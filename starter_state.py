import os

# THERE ARE VARIOUS WAYS TO CREATE STATE IN LANGGRAPH
# 1. USING typed Dict
from typing import TypedDict


class State(TypedDict):
    topic: str
    summary: str
    score: int


# 2. Using Pydantic BaseModel(good at type validation)
from pydantic import BaseModel, field_validator


class State(BaseModel):
    topic: str
    summary: str = ""
    score: int

    @field_validator("score")
    @classmethod
    def score_positive(cls, value):
        if value < 0:
            raise ValueError("Score must be positive")
        return value


# 3. using python dataclasses
# standard dataclasses but used rarely
from dataclasses import dataclass, field


@dataclass
class State:
    topic: str
    summary: str = ""
    score: int = field(default=0, metadata={"description": "Score must be positive"})


# 4.
from langgraph.graph import MessagesState


class State(MessagesState):
    # messages field is already included with add_messages reducer
    # just add your extra fields
    user_name: str
    language: str
