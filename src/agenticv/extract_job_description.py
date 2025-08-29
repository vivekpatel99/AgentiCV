"""job description data clean up."""

from langchain.globals import (
    set_llm_cache,
)  # https://langchain-ai.github.io/langgraph/tutorials/tnt-llm/tnt-llm/?h=cache#invoke
from langchain_community.cache import SQLiteCache
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END
from langgraph.graph.state import Command
from langmem import create_memory_store_manager
from typing_extensions import Literal

from src.agenticv.configuration import Configuration
from src.agenticv.schema.job_description_schema import JobDescription
from src.agenticv.states import State  # noqa: E402

set_llm_cache(SQLiteCache(database_path=".langchain.db"))


def extract_job_description_node(
    state: State, config: RunnableConfig
) -> Command[Literal["__end__"]]:
    """Extract job description from user's messages.

    This node extracts the job description from the user's messages and stores it in the memory store.
    It will only update the existing job description if it already exists.

    Args:
        state (State): The current conversation state.
        config (RunnableConfig): The configuration for the node.

    Returns:
        Command[Literal["__end__"]]: A command to go to the "__end__" node.
    """
    messages = state["messages"]
    config = Configuration.from_runnable_config(config)

    # Create cv manager
    job_description_model = create_memory_store_manager(
        config.job_description_model,
        namespace=("users", "{user_id}", "cv_data"),  # Isolate cv_data by user
        schemas=[JobDescription],
        enable_inserts=False,  # Update existing cv_data only
    )

    response = job_description_model.invoke({"messages": messages})
    job_description = JobDescription(**response[0]["value"]["content"])

    return Command(goto=END, update={"job_description": job_description})
