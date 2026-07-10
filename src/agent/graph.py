"""The agent as a LangGraph state machine.

Two nodes:
  - "agent": calls the LLM (with tools bound) on the message history
  - "tools": executes whatever tool calls the LLM requested

Control flow: agent -> (tool calls?) -> tools -> agent -> ... until the
LLM responds without requesting further tool calls, then END.

MemorySaver checkpoints state per thread_id, which is what gives each
conversation its own memory across turns.
"""
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src.agent.prompts import SYSTEM_PROMPT
from src.agent.tools import ALL_TOOLS


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def _build_llm():
    return ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools(ALL_TOOLS)


def _agent_node(state: AgentState, llm) -> AgentState:
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


def _should_continue(state: AgentState) -> str:
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else END


def build_graph():
    llm = _build_llm()

    graph = StateGraph(AgentState)
    graph.add_node("agent", lambda state: _agent_node(state, llm))
    graph.add_node("tools", ToolNode(ALL_TOOLS))
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", _should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    return graph.compile(checkpointer=MemorySaver())
