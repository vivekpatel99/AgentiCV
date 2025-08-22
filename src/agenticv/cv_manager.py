
""" CV manager subgraph definition."""

from langchain.chat_models import init_chat_model
from langchain_core.stores import BaseStore
from langchain_core.messages import HumanMessage, SystemMessage
from src.agenticv.configuration import Configuration
from src.agenticv.schema.cv_schema import CompleteCV
from src.agenticv.states import State
from langgraph.graph import StateGraph, MessagesState, START, END
from langchain_core.runnables.config import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

cfg = Configuration.from_runnable_config()
configurable_model = init_chat_model(
    configurable_fields=("model", "max_tokens", "api_key"),
)


def cv_formatter_node(
    state: State, config: RunnableConfig, store: BaseStore
) -> dict[str, any]:
    """ """

    model_config = {
        "model": cfg.cv_formatter_model,
        "max_tokens": cfg.cv_formatter_model_max_tokens,
    }
    # Get the user ID from the config
    user_id = config["configurable"]["user_id"]

    # Retrieve existing CV data
    namespace_for_memory = ("memory", user_id)
    existing_cv_data = store.get(namespace_for_memory, "cv_data")
    cv_formatter = (
        configurable_model.with_structured_output(CompleteCV)
        .with_retry(stop_after_attempt=cfg.cv_formatter_model_max_output_retries)
        .with_config(model_config)
    )

    CV_FORMAT_PROMPT = """ You are a CV formatting Agent. You have given unstructured CV data that are read from PyPDFLoader python tool. Your task is to format it properly"""
    cv_model: CompleteCV = cv_formatter.invoke(
        [
            SystemMessage(content=CV_FORMAT_PROMPT),
            HumanMessage(
                content=f"here is the data, `Vivek Patel` is the name of the person: {State['unformatted_cv']}"
            ),
        ]
    )
    return {
        State["cv_model"]: cv_model,
    }


def cv_updater_node(
    state: State, config: RunnableConfig, store: BaseStore
) -> dict[str, any]: ...


builder = StateGraph(State, config_schema=Configuration)
builder.add_node("cv_formatter", cv_formatter_node)

builder.add_edge(START, "cv_formatter")
builder.add_edge("cv_formatter", END)

# Store for long-term (across-thread) memory
across_thread_memory = InMemoryStore()

# Checkpointer for short-term (within-thread) memory
within_thread_memory = MemorySaver()

# Compile the graph with the checkpointer fir and store
graph = builder.compile(checkpointer=within_thread_memory, store=across_thread_memory)
