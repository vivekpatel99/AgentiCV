"""CV manager subgraph definition."""

from pathlib import Path

from langchain.chat_models import init_chat_model
from langchain.globals import (
    set_llm_cache,
)  # https://langchain-ai.github.io/langgraph/tutorials/tnt-llm/tnt-llm/?h=cache#invoke
from langchain_community.cache import SQLiteCache
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.func import entrypoint
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore
from langmem import create_memory_store_manager

# rootutils.setup_root(
#     search_from=str(Path.cwd().parent),
#     indicator=[".git", "pyproject.toml"],
#     pythonpath=True,
# )
from src.agenticv import utils  # noqa: E402
from src.agenticv.configuration import Configuration  # noqa: E402
from src.agenticv.schema.cv_schema import CompleteCV  # noqa: E402
from src.agenticv.states import State  # noqa: E402

set_llm_cache(SQLiteCache(database_path=".langchain.db"))
cv_model_json = Path.cwd().parent / "src/agenticv/schema" / "cv_schema.json"
# Set up store and models

store = InMemoryStore(
    index={
        "dims": 512,
        "embed": "ollama:mxbai-embed-large:latest",
    }
)


@entrypoint(store=store)
def cv_formatter_node(state: State, config: RunnableConfig):
    """Node that formats user's CV data using a chat model and updates the long-term memory with the formatted data.

    Args:
        state (State): The current state of the graph.
        config (RunnableConfig): The configuration for the node.

    Returns:
        dict: A dictionary containing the formatted CV data.
    """
    config = Configuration.from_runnable_config(config)

    # Create cv manager
    cv_manager = create_memory_store_manager(
        config.cv_manager_model,
        namespace=("users", "{user_id}", "cv_data"),  # Isolate cv_data by user
        schemas=[CompleteCV],
        enable_inserts=False,  # Update existing cv_data only
    )
    # TODO: read from the actually memory instead of json
    # results = store.search(("users", user_id, "cv_data"))
    unformatted_cv_data, links = utils.docx_reader(cv_model_json)

    cv_data = f"""<User Resume>:
    {unformatted_cv_data}
    links of certificates sections: {links}
    </User Resume>"""
    last_message = state["messages"]  # [-1]
    model = init_chat_model(
        config.cv_model, max_retries=config.cv_model_max_output_retries
    )
    # puts hyperlinks/links at proper places
    cv_with_links_response = model.invoke(
        [
            SystemMessage(
                content=f"""You are a helpful assistant and your task is to format the CV data given below, it read by `docxpy`.The links are separated from the CV data, your task is to extract the links and add them to the CV data at appropriate places :{cv_data}"""
            ),
        ]
        + last_message,
    )

    # Update cv_data with any new information
    response = cv_manager.invoke(
        {
            "messages": [
                HumanMessage(
                    content=last_message.content
                    + f" Here is the unformatted CV data {cv_with_links_response.content}"
                )
            ]
        }
    )
    utils.save_json(cv_model_json, response)

    # cv model validation
    cv_model = CompleteCV(**response[0]["value"]["content"])

    return {"cv_model": cv_model}


builder = StateGraph(State, context_schema=Configuration)
builder.add_node("cv_formatter_node", cv_formatter_node)

builder.add_edge(START, "cv_formatter_node")
builder.add_edge("cv_formatter_node", END)


if __name__ == "__main__":
    # Store for long-term (across-thread) memory
    across_thread_memory = InMemoryStore()

    # Checkpointer for short-term (within-thread) memory
    within_thread_memory = MemorySaver()

    # Compile the graph with the checkpointer fir and store
    graph = builder.compile(
        name="CV Manager",
    )  # , checkpointer=within_thread_memory, store=across_thread_memory)
    config = {"configurable": {"thread_id": "1", "user_id": "1"}}
    # result = graph.invoke(
    #     {
    #         "messages": [
    #             HumanMessage(
    #                 content="I received new TensorFlow Developer Professional Certificate from Coursera"
    #             )
    #         ]
    #     },
    #     config=config,
    # )
