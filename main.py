from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import AzureChatOpenAI
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver 
from langchain_core.runnables import RunnableConfig 
from langchain.agents.middleware import SummarizationMiddleware
from tools import search_tool_func, wikipedia_tool_func, save_to_txt_tool_func

load_dotenv()

def extract_and_print_summary(response):
    """Extract and print the summary from the agent response with error handling."""
    try:
        if response is None:
            print("Error: Response is None")
            return
        
        structured_response = response.get('structured_response')
        if structured_response is None:
            print("Error: No structured_response in response")
            return
        
        if hasattr(structured_response, 'summary'):
            print(structured_response.summary)
            print("Tools used:", structured_response.tools_used)
        else:
            print("Error: No summary attribute in structured_response")
    except Exception as e:
        print(f"Error processing response: {str(e)}")

# Define all the responses you want to get from the agent 
# in a structured format using Pydantic models
class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]

llm = AzureChatOpenAI(
    azure_deployment="o4-mini",
    api_version="2024-12-01-preview")

parser = PydanticOutputParser(pydantic_object=ResearchResponse)

# Used for summarization of in memory context
summarization_middleware =  SummarizationMiddleware(
            model=llm,
            trigger=("tokens", 4000),
            keep=("messages", 3)
        )

system_prompt = f"""
You are a research assistant that will help generate a research paper.
Answer the user query and use necessary tools.
If the question is not research related, convert it into a research-style answer.
"""

tools = [
    search_tool_func, 
    wikipedia_tool_func,
    save_to_txt_tool_func]

agent = create_agent(
    model = llm,
    tools = tools,
    middleware=[
       summarization_middleware
    ],
    system_prompt = system_prompt,
    response_format= ResearchResponse,
    checkpointer=InMemorySaver(),  # Non-Prod Grade cause it uses RAM
    debug=False
)

# thread_id is used to identify the conversation thread in the memory.
config: RunnableConfig = {"configurable": {"thread_id": "1"}}

print("Conversation started. Type 'q' or 'quit' to end.")
while True:
    query = input("Enter your research question (or 'q' to quit): ")
    if query.strip().lower() in ("q", "quit", "exit"):
        print("Ending conversation.")
        break

    try:
        response = agent.invoke(
            {"messages": [
                HumanMessage(query)
            ]},
            config
        )
    except Exception as e:
        print(f"Error invoking agent: {e}")
        # continue the loop so user can try another query
        cont = input("Press Enter to try another question, or type 'q' to quit: ")
        if cont.strip().lower() in ("q", "quit", "exit"):
            print("Ending conversation.")
            break
        else:
            continue

    extract_and_print_summary(response)

    cont = input("Press Enter to ask another question, or type 'q' to quit: ")
    if cont.strip().lower() in ("q", "quit", "exit"):
        print("Ending conversation.")
        break