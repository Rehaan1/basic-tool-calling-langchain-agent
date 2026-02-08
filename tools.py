from langchain_community.tools import WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.tools import tool, ToolRuntime
from datetime import datetime
from langchain.messages import HumanMessage

@tool
def get_last_user_message(runtime: ToolRuntime) -> str:
    """Get the most recent message from the user."""
    messages = runtime.state["messages"]

    # Find the last human message
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message.content

    return "No user messages found"

@tool("search")
def search_tool_func(query: str):
    """Search the web for information using DuckDuckGo.
    Args:
        query (str): The search query.
        Returns:
        str: The search results.
    """
    search = DuckDuckGoSearchRun()
    return search.run(query)

@tool("wikipedia")
def wikipedia_tool_func(query: str):
    """Search Wikipedia for information.
    Args:
        query (str): The search query.
        Returns:
        str: The search results from Wikipedia.
    """
    wiki = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=100)
    return wiki.run(query)

@tool("save_to_txt")
def save_to_txt_tool_func(content: str, filename: str = "research_summary.txt"):
    """Save content to a text file.
    Args:
        content (str): The content to save.
        filename (str): The name of the file to save to.
        Returns:
        str: A success message or error message.
    """
    try:
        with open(filename, "w") as f:
            f.write(content)
        return f"Content saved to {filename}"
    except Exception as e:
        return f"Error saving content to {filename}: {e}"