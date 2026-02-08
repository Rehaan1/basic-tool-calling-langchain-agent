from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import AzureChatOpenAI
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.runnables import RunnableConfig
from langchain.agents.middleware import SummarizationMiddleware
from tools import search_tool_func, wikipedia_tool_func, save_to_txt_tool_func

import logging
from typing import Optional, Tuple, Any

load_dotenv()


def setup_logging():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )


def extract_and_print_summary(response: Any) -> None:
    """Safely extract and print a structured summary from agent response."""
    if response is None:
        logging.error("Response is None")
        return

    structured_response = None
    try:
        # agent.invoke results are often dict-like; be defensive
        if isinstance(response, dict):
            structured_response = response.get("structured_response")
        else:
            structured_response = getattr(response, "structured_response", None)
    except Exception as e:
        logging.exception("Failed to read structured_response: %s", e)
        return

    if structured_response is None:
        logging.error("No structured_response found in agent response")
        return

    if hasattr(structured_response, "summary"):
        print(structured_response.summary)
        print("Tools used:", getattr(structured_response, "tools_used", "n/a"))
    else:
        logging.error("structured_response has no 'summary' attribute")


# Pydantic model for structured output
class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]


def build_agent() -> Tuple[Any, RunnableConfig]:
    """Create and return the agent and runnable config."""
    llm = AzureChatOpenAI(
        azure_deployment="o4-mini", 
        api_version="2024-12-01-preview"
    )

    summarization_middleware = SummarizationMiddleware(
        model=llm, 
        trigger=("tokens", 4000), 
        keep=("messages", 20)
    )

    system_prompt = (
        "You are a research assistant that will help generate a research paper.\n"
        "Answer the user query and use necessary tools.\n"
        "If the question is not research related, convert it into a research-style answer."
    )

    tools = [search_tool_func, wikipedia_tool_func, save_to_txt_tool_func]

    agent = create_agent(
        model=llm,
        tools=tools,
        middleware=[summarization_middleware],
        system_prompt=system_prompt,
        response_format=ResearchResponse,
        checkpointer=InMemorySaver(),
        debug=False,
    )

    config: RunnableConfig = {"configurable": {"thread_id": "1"}}
    return agent, config


def handle_query(agent: Any, config: RunnableConfig, query: str) -> Optional[Any]:
    """Invoke the agent for a single query and return the raw response or None on failure."""
    try:
        return agent.invoke({"messages": [HumanMessage(query)]}, config)
    except Exception:
        logging.exception("Error invoking agent for query: %s", query)
        return None


def interactive_loop(agent: Any, config: RunnableConfig) -> None:
    print("Conversation started. Type 'q' or 'quit' to end.")
    while True:
        query = input("Enter your research question (or 'q' to quit): ")
        if query.strip().lower() in ("q", "quit", "exit"):
            print("Ending conversation.")
            break

        response = handle_query(agent, config, query)
        extract_and_print_summary(response)

        cont = input("Press Enter to ask another question, or type 'q' to quit: ")
        if cont.strip().lower() in ("q", "quit", "exit"):
            print("Ending conversation.")
            break


def main(argv: Optional[list[str]] = None) -> None:
    setup_logging()
    agent, config = build_agent()

    interactive_loop(agent, config)


if __name__ == "__main__":
    main()