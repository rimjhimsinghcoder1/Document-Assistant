# Architecture Overview

## System Summary

This document provides a high-level, architectural explanation of the AI Document Assistant. It includes the overall workflow, major components, and design reasoning, without exposing proprietary templates, advanced agent logic, or internal optimisation techniques.

---

# 1. End-to-End Flow

```
PDF Upload → Text Extraction → Chunking → Local Embeddings → Vector Database
                         ↓                                      ↑
                 User Query → Query Embedding → Semantic Search → Retrieved Context → Answer
```

The agent layer operates above this workflow but is not detailed here for protection.

---

# 2. Components

## 2.1 PDF Processor

- Extracts text from uploaded documents.
- Uses a standard PDF parsing library.
- Outputs a clean text stream for chunking.

## 2.2 Chunking Engine

- Splits extracted text into overlapping segments.
- Window size: 1000 words with 200-word overlap.
- Overlap prevents context loss across chunk boundaries.

## 2.3 Embedding Layer

- Converts text chunks into numerical vector representations.
- Uses a local embedding model for cost efficiency.
- No API calls required for this step.

## 2.4 Vector Database

- Stores embeddings and chunk text.
- Efficient similarity search based on semantic distance.
- Enables fast retrieval even for large documents.

## 2.5 Query Engine

- Converts user queries to embeddings.
- Performs k-nearest-neighbour search in the vector database.
- Retrieves the most relevant chunks.

## 2.6 Answer Generator

- Takes retrieved context and the clarified question.
- Sends both to a language model for grounded generation.
- Includes rules:
  - Use only provided context.
  - Do not guess or fabricate.
  - Admit when information is unavailable.

---

# 3. Design Principles

## 3.1 Groundedness

The system forces the model to reference retrieved document segments only. This maximises reliability and minimises hallucinations.

## 3.2 Cost Efficiency

- Local embeddings eliminate recurring API costs.
- Only the final generation step uses a paid model (optional).
- Multi-model compatibility allows:
  - Local-only execution
  - Cloud-only execution
  - Hybrid execution

## 3.3 Flexibility

Supports switching between:

- Ollama local models
- OpenAI models
- HuggingFace models

All through a modular design.

## 3.4 reliability

Includes fallback behaviour for queries. If any part of the toolchain fails, the system defaults to the basic retrieval-and-answer pipeline.

---

# 4. Summary

The architecture demonstrates a complete end-to-end information retrieval and grounded generation pipeline. It balances practicality, performance, and clarity while keeping proprietary elements protected. It can be extended with additional tooling, larger models, or domain-specific workflows without changing the core structure.

