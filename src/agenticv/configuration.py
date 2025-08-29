"""Configuration for the Agent/App."""

import os
from enum import Enum
from typing import Any

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, Field

# ---------- Available models in .env files --------------------------------------------
LOCAL_EMBEDDING_MAXBAI = "ollama:mxbai-embed-large:latest"  # cw 512 - dim 512  # https://ollama.com/library/mxbai-embed-large
LOCAL_QWEN2_5_14B: str = "ollama:qwen2.5:14b"  # context windows 128K
LOCAL_QWEN3_8B: str = "ollama:qwen3:8b"  # 32K
LOCAL_QWEN3_14B: str = "ollama:qwen3:14b"  # 32K
LOCAL_GPT_OSS: str = "ollama:gpt-oss:20b"

GEMINI_2_0_FLASH: str = "google_genai:gemini-2.0-flash"  # 1M
GPT_4O_MINI: str = "openai:gpt-4o-mini"  # 128K
GPT_5_NANO: str = "openai:gpt-5-nano"  # 128K
SONAR: str = "perplexity:sonar"  # 128K
SONAR_PRO: str = "perplexity:sonar-pro"  # 200K


class SearchAPI(Enum):
    """Search APIs."""

    OPENAI = "openai"  # OpenAI Native Web Search
    TAVILY = "tavily"  # Tavily Search API
    DUCKDUCKGO = "duckduckgo"  # DuckDuckGo Search API
    NONE = "none"  # No search API


class Defaults(Enum):
    """all Defaults settings."""

    INPUT_MODEL = LOCAL_QWEN2_5_14B
    EMBEDDING_MODEL = LOCAL_EMBEDDING_MAXBAI
    CV_MODEL = LOCAL_QWEN3_8B
    JOB_DESCRIPTION_MODEL = LOCAL_GPT_OSS
    CV_MANAGER_MODEL = GPT_4O_MINI
    DATA_MATCHING_MODEL = SONAR_PRO
    STRATEGY_PLANNING_MODEL = SONAR
    COVERLETTER_GENERATION_MODEL = SONAR
    CV_GENERATION_MODEL = SONAR
    EVALUATION_MODEL = SONAR
    FINAL_EVALUATION_MODEL = GEMINI_2_0_FLASH
    FILE_GENERATION_MODEL = GEMINI_2_0_FLASH  # use MCP to generate files

    SEARCH_API = SearchAPI.TAVILY


class Configuration(BaseModel):
    """Configuration for the Agent/App."""

    @staticmethod
    def max_token_config(
        max_tokens: int, default: int = 10_000, description: str | None = None
    ) -> Any:
        """Create a max_tokens Field with OAP UI Config metadata.

        Args:
            max_tokens (int): The maximum number of tokens the model should output.
            default (int, optional): The default value in the OAP UI. Defaults to 10_000.
            description (str, optional): The description of the config in the OAP UI. Defaults to "Maximum output tokens for the model".

        Returns:
            Any: The Field object with the specified config.
        """
        return Field(
            default=max_tokens,
            metadata={
                "x_oap_ui_config": {
                    "type": "number",
                    "default": default,
                    "description": description or "Maximum output tokens for the model",
                },
            },
        )

    @staticmethod
    def max_structured_output_tries_config(
        max_tries: int, default: int = 3, description: str | None = None
    ) -> Any:
        """Create a max_structured_output_tries Field with OAP UI Config metadata.

        Args:
            max_tries (int): The maximum number of retries for structured output calls from models.
            default (int, optional): The default value in the OAP UI. Defaults to 3.
            description (str, optional): The description of the config in the OAP UI. Defaults to "Maximum number of retries for structured output calls from models".

        Returns:
            Any: The Field object with the specified config.
        """
        return Field(
            default=max_tries,
            metadata={
                "x_oap_ui_config": {
                    "type": "number",
                    "default": default,
                    "min": 1,
                    "max": 10,
                    "description": description
                    or "Maximum number of retries for structured output calls from models",
                },
            },
        )

    # --- Data input Model ---------------------------------------------------------------------
    data_input_model: str = Field(
        default=Defaults.INPUT_MODEL.value,
        metadata={
            "x_oap_ui_config": {
                "type": "text",
                "default": Defaults.INPUT_MODEL.value,
                "description": "Take job description or updated CV information as input. and decide next plan of action",
            },
        },
    )

    data_input_model_max_tokens: int = max_token_config(10_000)
    data_input_model_max_output_retries: int = max_structured_output_tries_config(3)

    # --- Embedding Model ---------------------------------------------------------------------
    embedding_model: str = Field(
        default=Defaults.EMBEDDING_MODEL.value,
        metadata={
            "x_oap_ui_config": {
                "type": "text",
                "default": Defaults.EMBEDDING_MODEL.value,
                "description": "Model for creating embedding for CV data.",
            },
        },
    )
    embedding_model_max_dim: int = max_token_config(
        768, description="Embedding vector's dimensions"
    )  # 768 -> adds full capacity to capture nuances of text (fine details between each skill and projects)

    # --- CV Formatter Model ---------------------------------------------------------------------
    cv_model: str = Field(
        default=Defaults.CV_MODEL.value,
        metadata={
            "x_oap_ui_config": {
                "type": "text",
                "default": Defaults.CV_MODEL.value,
                "description": "Model for fetching information from the web. NOTE: Make sure your Info Fetch Model supports the selected search API.",
            },
        },
    )
    cv_model_max_tokens: int = max_token_config(10_000)
    cv_model_max_output_retries: int = max_structured_output_tries_config(3)

    cv_manager_model: str = Field(
        default=Defaults.CV_MANAGER_MODEL.value,
        metadata={
            "x_oap_ui_config": {
                "type": "text",
                "default": Defaults.CV_MANAGER_MODEL.value,
                "description": "Model for fetching information from the web. NOTE: Make sure your Info Fetch Model supports the selected search API.",
            },
        },
    )

    # --- Job description Formatter Model ---------------------------------------------------------------------
    job_description_model_max_tokens: int = max_token_config(10_000)
    job_description_model_max_output_retries: int = max_structured_output_tries_config(
        3
    )

    job_description_model: str = Field(
        default=Defaults.JOB_DESCRIPTION_MODEL.value,
        metadata={
            "x_oap_ui_config": {
                "type": "text",
                "default": Defaults.JOB_DESCRIPTION_MODEL.value,
                "description": "Model for clean up and format job description.",
            },
        },
    )

    # --- Data matching Model --------------------------------------------------------------------------
    data_matching_model: str = Field(
        default=Defaults.DATA_MATCHING_MODEL.value,
        metadata={
            "x_oap_ui_config": {
                "type": "text",
                "default": Defaults.DATA_MATCHING_MODEL.value,
                "description": "Model will compare/match data from the web with CV data",
            },
        },
    )
    data_matching_model_max_tokens: int = max_token_config(10_000)
    search_api: SearchAPI = Field(
        default=Defaults.SEARCH_API.value,
        metadata={
            "x_oap_ui_config": {
                "type": "select",
                "default": "tavily",
                "options": [
                    {"label": "Tavily", "value": SearchAPI.TAVILY.value},
                    {
                        "label": "OpenAI Native Web Search",
                        "value": SearchAPI.OPENAI.value,
                    },
                    {"value": "none", "label": "None"},
                ],
                "description": "Search API to use for research. NOTE: Make sure your Researcher Model supports the selected search API.",
            },
        },
    )
    # --- Strategy Planning Model --------------------------------------------------------------------------
    strategy_planning_model: str = Field(
        default=Defaults.STRATEGY_PLANNING_MODEL.value,
        metadata={
            "x_oap_ui_config": {
                "type": "text",
                "default": Defaults.STRATEGY_PLANNING_MODEL.value,
                "description": "Model for planning strategies for adapting CV and cover letter to job requirements",
            },
        },
    )
    strategy_planning_model_max_tokens: int = max_token_config(10_000)

    # --- Cover Letter Generation Model -----------------------------------------------------------------
    cover_letter_generation_model: str = Field(
        default=Defaults.COVERLETTER_GENERATION_MODEL.value,
        metadata={
            "x_oap_ui_config": {
                "type": "text",
                "default": Defaults.COVERLETTER_GENERATION_MODEL.value,
                "description": "Model for summarizing research results from Tavily search results",
            },
        },
    )
    cover_letter_generation_model_max_tokens: int = max_token_config(10_000)

    max_structured_output_retries: int = max_structured_output_tries_config(3)

    # --- CV Generation Model --------------------------------------------------------------------------
    cv_generation_model: str = Field(
        default=Defaults.CV_GENERATION_MODEL.value,
        metadata={
            "x_oap_ui_config": {
                "type": "text",
                "default": Defaults.CV_GENERATION_MODEL.value,
                "description": "Model for generating CV based on job requirements",
            },
        },
    )
    cv_generation_model_max_tokens: int = max_token_config(10_000)

    # --- Evaluator Model --------------------------------------------------------------------------
    evaluator_model: str = Field(
        default=Defaults.EVALUATION_MODEL.value,
        metadata={
            "x_oap_ui_config": {
                "type": "text",
                "default": Defaults.EVALUATION_MODEL.value,
                "description": "Evaluates the CV and cover letter based on job requirements",
            },
        },
    )
    evaluation_max_tokens: int = max_token_config(10_000)
    evaluator_max_tries: int = max_structured_output_tries_config(3)

    # --- Final Evaluator Model --------------------------------------------------------------------------
    final_evaluator_model: str = Field(
        default=Defaults.FINAL_EVALUATION_MODEL.value,
        metadata={
            "x_oap_ui_config": {
                "type": "text",
                "default": Defaults.FINAL_EVALUATION_MODEL.value,
                "description": "Final evaluates the CV and cover letter format and input data",
            },
        },
    )
    final_evaluation_max_tokens: int = max_token_config(10_000)
    final_evaluator_max_tries: int = max_structured_output_tries_config(3)

    # --- FILE Generation Model --------------------------------------------------------------------------
    file_generator_model: str = Field(
        default=Defaults.FILE_GENERATION_MODEL.value,
        metadata={
            "x_oap_ui_config": {
                "type": "text",
                "default": Defaults.FILE_GENERATION_MODEL.value,
                "description": "Generate formatted CV and Cover Letter files",
            },
        },
    )
    file_generator_max_tokens: int = max_token_config(10_000)
    file_generator_max_tries: int = max_structured_output_tries_config(3)

    @classmethod
    def from_runnable_config(
        cls,
        config: RunnableConfig | None = None,
    ) -> "Configuration":
        """Create a Configuration instance from a RunnableConfig."""
        configurable = config.get("configurable", {}) if config else {}
        field_names = list(cls.model_fields.keys())
        values: dict[str, Any] = {
            field_name: os.environ.get(field_name.upper(), configurable.get(field_name))
            for field_name in field_names
        }
        return cls(**{k: v for k, v in values.items() if v is not None})
