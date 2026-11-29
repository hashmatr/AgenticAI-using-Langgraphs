
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from typing import TypedDict, Annotated
from langchain_core.messages import HumanMessage, BaseMessage
from langgraph.graph.message import add_messages
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool
from langchain_mcp_adapters.client import MultiServerMCPClient

import os
import sqlite3
import asyncio

load_dotenv()

# API KEY
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY is missing from .env")


# LLM
llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    groq_api_key=api_key
)



# SEARCH TOOL
search_tool = DuckDuckGoSearchRun(region="us-en")


# CALCULATOR TOOL locally running using stdio mcp server
client = MultiServerMCPClient(
    {
        "arith": {
            "transport": "stdio",
            "command": "python3",
            "args": ["/Users/nitish/Desktop/mcp-math-server/main.py"],
        },
        "expense": {
            "transport": "streamable_http",  # if this fails, try "sse"
            "url": "https://splendid-gold-dingo.fastmcp.app/mcp"
        }
    }
)



# @tool
# def calculator(
#     first_num: float,
#     second_num: float,
#     operator: str
# ) -> dict:
#     """
#     Perform basic mathematical operations.
#     Supported operators: add, sub, mul, div.
#     """

#     try:
#         if operator == "add":
#             result = first_num + second_num

#         elif operator == "sub":
#             result = first_num - second_num

#         elif operator == "mul":
#             result = first_num * second_num

#         elif operator == "div":
#             if second_num == 0:
#                 return {"error": "Division by zero is not allowed"}
#             result = first_num / second_num

#         else:
#             return {"error": "Unsupported operator"}

#         return {
#             "first_num": first_num,
#             "second_num": second_num,
#             "operator": operator,
#             "result": result
#         }

#     except Exception as e:
#         return {"error": str(e)}

# CHAT STATE
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# BUILD GRAPH
async  def build_graph():

    tools = await client.get_tools()

    async def ChatBot(state: ChatState):

        messages = state["messages"]

        response = await llm_with_tools.ainvoke(messages)

        return {"messages": [response]}


    # TOOL NODE
    tool_node = ToolNode(tools)


    # GRAPH
    graph = StateGraph(ChatState)

    graph.add_node("ChatBot", ChatBot)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "ChatBot")

    graph.add_conditional_edges(
        "ChatBot",
        tools_condition
    )

    graph.add_edge("tools", "ChatBot")

    # COMPILE
    chatbot = graph.compile(
    )

    return chatbot


# MAIN FUNCTION
async def main():

    chatbot = await build_graph()

    config = {
        "configurable": {
            "thread_id": "user_1"
        }
    }

    result = await chatbot.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="Find the modulus of 12343 and give the answer like a commentator"
                )
            ]
        },
        config=config
    )

    print(result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
