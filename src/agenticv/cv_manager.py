""" CV manager subgraph definition."""
from src.agenticv.schema.cv_schema import CompleteCV
from langchain.chat_models import init_chat_model
from src.agenticv.configuration import Configuration

cfg = Configuration.from_runnable_config()
configurable_model = init_chat_model(
    configurable_fields=("model", "max_tokens", "api_key"),
)
model_config = {
    "model": cfg.cv_formatter_model,
    "max_tokens": cfg.cv_formatter_model_max_tokens,
}
cv_formatter = (
    configurable_model.with_structured_output(CompleteCV)
    .with_retry(stop_after_attempt=cfg.cv_formatter_model_max_output_retries)
    .with_config(model_config)
)

if __name__ == "__main__":
    CV_FORMAT_PROMPT = """ You are a CV formatting Agent. You have given unstructured CV data that are read from PyPDFLoader python tool. Your task is to format it properly"""

    cv_model: CompleteCV = cv_formatter.invoke(
        [
            SystemMessage(content=CV_FORMAT_PROMPT),
            HumanMessage(
                content=f"here is the data, `Vivek Patel` is the name of the person: {unformatted_cv_data}"
            ),
        ]
    )
