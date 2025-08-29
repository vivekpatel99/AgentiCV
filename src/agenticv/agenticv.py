"""Main file for the AgentiCV app."""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

# rootutils.setup_root(
#     search_from=str(Path.cwd().parent),
#     indicator=[".git", "pyproject.toml"],
#     pythonpath=True,
# )
from src.agenticv.configuration import Configuration  # noqa: E402
from src.agenticv.cv_manager import cv_formatter_node
from src.agenticv.data_inputs import data_inputs_node
from src.agenticv.extract_job_description import extract_job_description_node
from src.agenticv.states import State  # noqa: E402

builder = StateGraph(State, context_schema=Configuration)
builder.add_node("data_inputs_node", data_inputs_node)
builder.add_node("cv_formatter_node", cv_formatter_node)
builder.add_node("extract_job_description_node", extract_job_description_node)

builder.add_edge(START, "data_inputs_node")
builder.add_edge("cv_formatter_node", END)
builder.add_edge("extract_job_description_node", END)

# Store for long-term (across-thread) memory
across_thread_memory = InMemoryStore()

# Checkpointer for short-term (within-thread) memory
within_thread_memory = MemorySaver()
graph = builder.compile(
    name="AgentiCV"
)  # , checkpointer=within_thread_memory, store=across_thread_memory)
