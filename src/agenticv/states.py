"""State of conversation between Agent and User."""

from operator import add
from typing import Annotated

from pydantic import BaseModel


class State(BaseModel):
    """State of conversation between Agent and User."""

    message: str = Annotated[list[str], add]
    cv_data: str
    cover_letter: str
    job_description: str
