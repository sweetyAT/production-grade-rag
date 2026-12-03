# Architecture Diagrams

## 1. Query flow
What happens when a user asks a question: PII redaction, input guardrail, planner, retrieval,
reranking, relevance check, answer generation, optional NeMo output rail and PII redaction of the answer.

![Query flow](images/query_flow.png)

## 2. Ingestion flow
How documents are parsed, chunked, embedded and stored in Qdrant.

![Ingestion flow](images/ingestion_flow.png)

The Mermaid sources are in `diagrams/` (`query_flow.mmd`, `ingestion_flow.mmd`).
