"""Call setup_tracing() once at process start to enable LangSmith tracing.

No-ops quietly if LANGCHAIN_API_KEY isn't set, so the agent still runs
fine without an observability backend configured - useful if you're
demoing without wanting to explain a missing key.
"""
import os


def setup_tracing(project: str = "research-agent") -> None:
    if os.environ.get("LANGCHAIN_API_KEY"):
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
        os.environ.setdefault("LANGCHAIN_PROJECT", project)
