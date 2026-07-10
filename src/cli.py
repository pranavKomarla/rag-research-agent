"""Interactive terminal chat loop over the LangGraph agent.

Usage:
    python -m src.cli
"""
import uuid

from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import HumanMessage

from src.agent.graph import build_graph
from src.observability.tracing import setup_tracing


def main():
    setup_tracing()
    graph = build_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    print("Research Agent (type 'exit' to quit)\n")
    while True:
        query = input("You: ").strip()
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue

        result = graph.invoke({"messages": [HumanMessage(content=query)]}, config)
        answer = result["messages"][-1].content
        print(f"\nAgent: {answer}\n")


if __name__ == "__main__":
    main()
