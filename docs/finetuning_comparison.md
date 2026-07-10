# RAG vs. LoRA vs. Full Fine-Tuning

This project uses RAG rather than fine-tuning. This doc explains the
tradeoffs and why RAG fits this use case.

## The three approaches

**RAG (what this project uses).** Keep the base model frozen. At query time,
retrieve relevant passages from an external knowledge store (here, Chroma)
and pass them into the prompt as context. The model's weights never change;
only what it "sees" at inference time changes.

**LoRA (Low-Rank Adaptation).** Freeze the base model's weights and inject
small trainable low-rank matrices into specific layers (typically attention
projections). Only those new matrices are trained, which is usually well
under 1% of the total parameter count. The result is a small adapter file
that gets merged with or loaded alongside the base model.

**Full fine-tuning.** Update all of the model's parameters on a training
set. Most expressive, most expensive: needs the most compute, the most
data, and produces a full new copy of the model's weights per task.

## Why this project uses RAG

1. **The knowledge changes.** If you add or update a paper, ingestion picks
   it up immediately - no retraining. A fine-tuned model would need to be
   retrained (or re-adapted) every time the underlying documents change.
2. **Grounding and citation.** RAG lets you point to the exact passage an
   answer came from. A fine-tuned model bakes facts into its weights with
   no easy way to trace an answer back to a source, which makes
   hallucination harder to catch.
3. **Cost.** Standing up a vector index over a handful of PDFs costs
   pennies. Even LoRA fine-tuning needs a training loop, a dataset, and
   GPU time - overkill for "answer questions about these documents."
4. **No new skill is needed.** Fine-tuning earns its cost when you need the
   model to behave differently - a new output format, a new tone, a
   specialized reasoning pattern, a new language. This project only needs
   the model to answer honestly using supplied context, which prompting
   already handles.

## When you'd reach for fine-tuning instead

- **LoRA** is a good fit when you need consistent behavior change (e.g. a
  support bot that always follows a specific tone/format) and can't get
  there reliably through prompting alone, but don't want the cost of full
  fine-tuning. It's also commonly used to adapt smaller open-weight models
  to a narrow task cheaply.
- **Full fine-tuning** makes sense at larger scale: you have a large,
  high-quality labeled dataset, the behavior change is deep (e.g. teaching
  a base model an entirely new domain's reasoning patterns), and you have
  the infrastructure to retrain and re-validate whenever requirements
  change.
- In practice, **RAG and fine-tuning are not mutually exclusive.** A
  production system might fine-tune a model to follow a house style and
  tool-calling format, *and* use RAG to ground it in current facts. Each
  solves a different problem: fine-tuning changes how the model behaves;
  RAG changes what it knows at the moment of answering.

## Summary table

| | RAG | LoRA | Full fine-tune |
|---|---|---|---|
| Updates model weights | No | Small subset | All |
| Good for changing facts | Yes | No | No |
| Good for changing behavior/style | Limited (via prompt) | Yes | Yes |
| Cost to update | Very low (re-index) | Moderate (short training run) | High |
| Traceability / citations | Yes | No | No |
| Infra needed | Vector DB | GPU + training loop | Significant GPU + training loop |
