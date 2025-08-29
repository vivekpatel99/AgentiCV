"""Initial data inputs between Agent and User."""

from dataclasses import dataclass

from langchain.chat_models import init_chat_model
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    get_buffer_string,
)
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import Command
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel
from typing_extensions import Literal

# rootutils.setup_root(
#     search_from=str(Path.cwd().parent),
#     indicator=[".git", "pyproject.toml"],
#     pythonpath=True,
# )
from src.agenticv.configuration import Configuration  # noqa: E402
from src.agenticv.states import State  # noqa: E402


@dataclass(kw_only=True)
class CVUpdate(BaseModel):
    """State of CV update between Agent and User. If true then CV update node is called else continue with next node."""

    is_cv_update: bool


def data_inputs_node(
    state: State, config: RunnableConfig
) -> Command[Literal["cv_formatter_node", "extract_job_description_node"]]:
    """Decides whether CV needs to be updated or not. If true then CV update node is called else continue with next node."""
    config = Configuration.from_runnable_config(config)
    model = init_chat_model(
        config.cv_model, max_retries=config.cv_model_max_output_retries
    )
    structured_model = model.with_structured_output(CVUpdate)

    messages = state["messages"]
    system_message = SystemMessage(
        content="You are help full AI assistant and you task is to read user conversation and decide, User will give you 2 types of inputs, once is update CV data and other is job description,if user give you job description then you should return false and if your ask you to update cv data then return true, here is the conversation so far:"
        "<messages>" + get_buffer_string(messages) + "</messages>"
    )

    response: CVUpdate = structured_model.invoke([system_message])
    if response:  # call cv update
        Command(update={"messages": messages}, goto="cv_formatter_node")
    else:
        # continue with workflow
        Command(update={"messages": messages}, goto="extract_job_description_node")


builder = StateGraph(State, context_schema=Configuration)
builder.add_node("data_inputs_node", data_inputs_node)

builder.add_edge(START, "data_inputs_node")
builder.add_edge("data_inputs_node", END)


if __name__ == "__main__":
    # Store for long-term (across-thread) memory
    across_thread_memory = InMemoryStore()

    # Checkpointer for short-term (within-thread) memory
    within_thread_memory = MemorySaver()

    # Compile the graph with the checkpointer fir and store
    graph = builder.compile(
        name="Data Inputs"
    )  # checkpointer=within_thread_memory, store=across_thread_memory)
    config = {"configurable": {"thread_id": "1", "user_id": "1"}}
    result = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content="I received new TensorFlow Developer Professional Certificate from Coursera"
                )
            ]
        },
        config=config,
    )
