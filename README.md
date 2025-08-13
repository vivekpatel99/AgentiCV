# AgenticV

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python Version](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Linter: Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)


## 🚀 Overview

![Architecture Diagram](docs/agent_graph.excalidraw.png)

**Key Features:**



## 🎯 What It Does


## 🏗️ Architecture

The project is built on a multi-agent architecture orchestrated by LangGraph. Each agent has a specialized role, ensuring a clear separation of concerns and making the system modular and extensible.

## ✨ Example Outputs

You can find more generated project plans in the [`generated_examples/`](./generated_examples/) directory

### Agent Workflow

## 🛠️ Technology Stack

| Category          | Technology / Library | Justification                                                                    |
| ----------------- | -------------------- | -------------------------------------------------------------------------------- |
| **Orchestration** | LangGraph            | Provides a powerful way to build stateful, multi-agent applications with cycles. |
| **Language**      | Python 3.13+         | Modern Python features and strong support for AI/ML libraries.                   |
| **AI Models**     | OpenAI, Perplexity   | Access to powerful Large Language Models for generation and reasoning.           |
| **Web Research**  | Tavily               | Specialized search API for AI agents, providing concise and relevant results.    |
| **Logging**       | Loguru               | Simple and powerful logging for better debugging and monitoring.                 |
| **Testing**       | pytest               | Standard for testing in the Python ecosystem, enabling robust test suites.       |
| **Environment**   | uv, python-dotenv    | Fast, modern package management and easy handling of environment variables.      |

## 🎨 Project Structure

```

```

## 🚦 Getting Started

### Prerequisites

- Python 3.13+
- `uv` package manager (installation instructions)

### Quick Start

1. **Clone the repository:**

   ```bash
   https://github.com/vivekpatel99/AgentiCV.git
   cd AgentiCV
   ```

2. **Create and Activate Virtual Environment (using `uv`)/Setup Project Environment:**

   ```bash
   # This command creates a virtual environment in .venv if it doesn't exist,
   # and installs the dependencies specified in pyproject.toml
   uv sync
   ```

3. **Set up Environment Variables:**

   - **`.env` file (Recommended for Local Development)**

     - Create a `.env` file in the project root by copying the example: `cp .env.example .env`
     - Add your credentials and configurations:

     ```dotenv
        # .env
        TAVILY_API_KEY=your_tavily_api_key
        LANGCHAIN_API_KEY=
        OPENAI_API_KEY=

        LANGSMITH_PROJECT=
        LANGCHAIN_TRACING_V2=true
     ```

     - To have VS Code automatically load the `.env` file, add the following line to your `.vscode/settings.json`:

     ```json
     "python.envFile": "${workspaceFolder}/.env"
     ```

### Usage

```bash
# Run the main application (update with your actual entry point)
langgraph dev # select project_planning_genie graph
```

## 🔮 Future Enhancements


## 📚 Reference
