# Basic Tool-Calling LangChain Agent (Template)

About

- Template for a basic tool-calling LangChain agent using recent LangChain updates.
- Demonstrates constructing an agent, adding tools, running interactively or with a single-question CLI, and lightweight in-memory checkpointing.

Repository layout

- [main.py](main.py) — entrypoint: builds the agent, provides interactive REPL and `--question` single-call mode.
- [tools.py](tools.py) — example tool implementations wired into the agent (search, wikipedia, save-to-txt).
- [requirements.txt](requirements.txt) — Python dependencies.

Prerequisites

- Python 3.10+ recommended.
- Create a `.env` file or environment variables required by your LLM provider.
- Install dependencies:

```bash
pip install -r requirements.txt
```

Quick start

Interactive mode (REPL):

```bash
python main.py
```

Behavior

- `main.py` constructs an `AzureChatOpenAI` model, injects a `SummarizationMiddleware`, and registers tools from `tools.py`.
- The agent returns structured responses defined by a `pydantic` model.
- The REPL repeats until you type `q`, `quit`, or `exit`.

Logging and noise control

- `main.py` configures a root logger for convenience. If you see a lot of internal library logs (LangChain, Azure SDK, HTTP libs), reduce verbosity by editing `setup_logging()` in [main.py](main.py):

```python
def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # reduce noise from noisy libraries
    for name in ("langchain", "langgraph", "urllib3", "azure"):
        logging.getLogger(name).setLevel(logging.WARNING)
```

- To suppress stack traces for handled exceptions, replace `logging.exception(...)` with `logging.error(...)` in the small wrapper that invokes the agent.

Notes

- The included `InMemorySaver` is not production-grade; it keeps state in RAM and is useful for demos only.
- Adjust `SummarizationMiddleware` triggers and `keep` settings in [main.py](main.py) to fit your memory/summarization needs.

Want help running the script or tuning logging levels? Ask and I can apply the changes.
