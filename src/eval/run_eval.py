"""Run the fixed question set through the agent and score answers with Ragas.

Usage:
    python -m src.eval.run_eval

Update src/eval/questions.json to match whatever papers you actually
ingest - the ground_truth values shipped here are generic RAG/agent/
fine-tuning facts intended to match the suggested paper topics.
"""
import json
import uuid

from dotenv import load_dotenv

load_dotenv()

from datasets import Dataset
from langchain_core.messages import HumanMessage
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from src.agent.graph import build_graph
from src.retrieval.vector_store import VectorStore


def run():
    with open("src/eval/questions.json") as f:
        cases = json.load(f)

    store = VectorStore()
    graph = build_graph()

    questions, answers, contexts, ground_truths = [], [], [], []

    for case in cases:
        q = case["question"]
        config = {"configurable": {"thread_id": str(uuid.uuid4())}}
        result = graph.invoke({"messages": [HumanMessage(content=q)]}, config)
        answer = result["messages"][-1].content

        retrieved = store.similarity_search(q, k=4)

        questions.append(q)
        answers.append(answer)
        contexts.append([d.page_content for d in retrieved])
        ground_truths.append(case["ground_truth"])

    dataset = Dataset.from_dict(
        {
            "question": questions,
            "answer": answers,
            "contexts": contexts,
            "ground_truth": ground_truths,
        }
    )

    scores = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    )
    print(scores)
    scores.to_pandas().to_csv("src/eval/eval_results.csv", index=False)
    print("\nSaved detailed results to src/eval/eval_results.csv")


if __name__ == "__main__":
    run()
