"""Tools the agent can call. Each is a plain function wrapped with @tool -
LangGraph's ToolNode introspects the docstring/signature to build the
schema the LLM sees, so keep docstrings accurate; the model relies on
them to decide when to call each tool.
"""
import ast
import operator as op
import os

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_core.tools import tool

from src.retrieval.vector_store import VectorStore

# Lazily constructed on first use rather than at import time, so that
# importing this module (e.g. from eval or a notebook) doesn't require
# OPENAI_API_KEY to already be set just to build the tool list.
_store = None


def _get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store


_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.USub: op.neg,
}


def _safe_eval(node):
    """Evaluate a parsed arithmetic AST node without using eval()."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp):
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp):
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Unsupported expression")


@tool
def retrieve_documents(query: str) -> str:
    """Search the local document library for passages relevant to the query.
    Use this for questions about the ingested papers/notes."""
    results = _get_store().similarity_search(query, k=4)
    if not results:
        return "No relevant passages found."
    return "\n\n".join(
        f"[{d.metadata.get('source', 'unknown')}] {d.page_content}" for d in results
    )


@tool
def web_search(query: str) -> str:
    """Search the web for current information not covered by the local
    document library (e.g. news, recent releases, prices)."""
    if not os.environ.get("TAVILY_API_KEY"):
        return "Web search is not configured (missing TAVILY_API_KEY)."
    search = TavilySearchResults(max_results=3)
    results = search.invoke(query)
    return "\n\n".join(f"{r['url']}: {r['content']}" for r in results)


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression, e.g. '12.5 * (3 + 4)'."""
    try:
        result = _safe_eval(ast.parse(expression, mode="eval").body)
        return str(result)
    except Exception as e:
        return f"Could not evaluate expression: {e}"


ALL_TOOLS = [retrieve_documents, web_search, calculator]
