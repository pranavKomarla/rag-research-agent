# Research Agent

A small RAG + tool-calling agent built to cover the core concepts for a
GenAI engineer interview: retrieval-augmented generation, agentic tool use,
prompt engineering with structured outputs, evaluation/observability, and a
written comparison of RAG vs. fine-tuning approaches.

## What it does

Ask it a question. An agent (LangGraph) decides whether to answer from a
local library of ingested PDFs (RAG), search the web, do a calculation, or
some combination - then answers with citations back to source passages. It
remembers the conversation within a session, traces every call if LangSmith
is configured, and ships with an eval script that scores answer quality
against a fixed question set.

## Project structure

```
data/papers/          # drop your PDFs here
data/chroma_db/        # vector index (created by ingestion, gitignored)
scripts/ingest.py      # builds the vector index from data/papers
src/ingestion/         # PDF loading + chunking
src/retrieval/         # embeddings + vector store wrapper (Chroma)
src/agent/             # tools, prompts, structured-output schemas, LangGraph graph
src/observability/     # LangSmith tracing setup
src/eval/              # fixed question set + Ragas evaluation script
src/cli.py             # terminal chat interface
app_streamlit.py        # Streamlit chat UI
docs/finetuning_comparison.md  # RAG vs. LoRA vs. full fine-tune writeup
```

## Setup

1. Create a virtual environment and install dependencies:
   ```
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Copy `.env.example` to `.env` and fill in `OPENAI_API_KEY` (required).
   `TAVILY_API_KEY` and the `LANGCHAIN_*` keys are optional - the agent
   still runs without them, just without web search / tracing.
3. Drop 5-10 PDFs into `data/papers/` (see `data/papers/README.md` for
   suggestions).
4. Build the vector index:
   ```
   python -m scripts.ingest
   ```

## Running it

CLI:
```
python -m src.cli
```

Streamlit UI:
```
streamlit run app_streamlit.py
```

## Evaluation

```
python -m src.eval.run_eval
```

Runs the questions in `src/eval/questions.json` through the agent and
scores faithfulness, answer relevancy, context precision, and context
recall with Ragas. Update `questions.json` to match whatever papers you
actually ingest - the shipped ground truths are generic RAG/agent/
fine-tuning facts matching the suggested paper topics. Results are printed
and saved to `src/eval/eval_results.csv`.

## Architecture

At a high level, a question flows through the system like this:

```
                 ┌────────────────────┐
   Your PDFs --> │   Ingestion         │ --> Vector database
                 │ (load + chunk +     │     (stores embedded
                 │  embed documents)   │      document chunks)
                 └────────────────────┘
                                              │
                                              │ relevant passages
                                              ▼
   You ask a                         ┌─────────────────┐
   question -----------------------> │      Agent        │
   (CLI or web chat)                 │ (decides what to  │
                                      │  do, then answers)│
                                      └─────────────────┘
                                        │       │       │
                                        ▼       ▼       ▼
                                 Document   Web      Calculator
                                 retrieval  search
                                        │       │       │
                                        └───────┴───────┘
                                              │
                                              ▼
                                     Answer, with sources
                                     (sent back to you)
```

The flow has two phases. First, an offline ingestion step turns your raw
documents into searchable chunks stored in a vector database - this only
needs to happen once, or whenever you add new documents. Second, at
question time, the agent looks at what you asked and decides for itself
which resource(s) it needs: pull passages from your documents, search the
web for anything current, run a calculation, or some combination - then
composes an answer from whatever it gathered. The agent keeps a memory of
the conversation, so follow-up questions build on earlier turns, and every
decision it makes can be traced and reviewed afterward. The evaluation
step (above) is really just this same flow, run automatically against a
fixed set of test questions so answer quality can be measured rather than
eyeballed.
