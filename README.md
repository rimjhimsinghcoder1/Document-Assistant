# Rimjhim AI Dicument Assistant


---

# **README.md (Final GitHub Version)**

**AI Document Assistant (RAG + Agent System)**
Author: Rimjhim (Rémy) Singh

## Overview

This repository contains an AI-powered document question-answering system that I independently designed and developed. The system addresses a common industry challenge: large language models often hallucinate when answering queries about documents.
To solve this, the system retrieves relevant document sections first and then generates grounded answers strictly based on retrieved content.

The project includes:

* A high-accuracy Retrieval-Augmented Generation (RAG) engine
* An intelligent Agent layer powered by the ReAct pattern
* A cost-efficient architecture using local embeddings
* A user-facing application for PDF upload and semantic querying

This repository contains a safe, selective version of the system suitable for public demonstration.

## Key Features

### 1. Retrieval-Augmented Generation (RAG)

* PDF ingestion and text extraction
* Overlapping chunking (1000 words with 200-word overlap) to preserve context across boundaries
* Local vector embeddings using SentenceTransformers (zero embedding cost)
* Vector storage and retrieval using ChromaDB
* Context-based answer generation with strict grounding rules

### 2. Intelligent Agent Layer

* Implements ReAct (Reasoning + Acting) logic
* Automatically selects the correct tool (document search, calculator, Wikipedia, etc.)
* Includes reliability-first fallback to the RAG engine in case of tool failure or LLM timeout

### 3. Cost-Optimised Architecture

* Local embedding generation avoids API embedding costs
* Only the final answer generation uses OpenAI
* Queries cost approximately $0.001 compared to typical $0.01
* Supports multiple LLM backends:

  * Ollama (local)
  * HuggingFace models
  * OpenAI models

### 4. Source Transparency

* Each response includes which document chunks were used
* Enhances trustworthiness and reduces hallucination risks

### 5. User Interface

* Streamlit application
* PDF upload and processing
* Query input and answer display
* Conversation history
* Source citation view
* Export features
* Basic analytics

## Architecture Summary

High-level workflow:

```
PDF → Text Extraction → Chunking → Local Embeddings → Vector DB
        ↓                                       ↑
   User Query → Query Embedding → Semantic Search → Retrieved Context → Answer
```

An agent layer sits above this workflow to enable advanced tool usage and fallback behaviour.

## Repository Structure

```
ai-document-assistant/
│
├── README.md
├── CODE_SNIPPETS.md
├── ARCHITECTURE.md
├── app_demo.py
├── requirements.txt
├── screenshots/
└── .env.example
```

## What This Repository Includes (Safe for Public Use)

* Selective code snippets demonstrating core logic
* High-level architectural documentation
* A minimal demonstration version of the application
* Screenshots of the working interface

## What Is Not Included (Protected IP)

* Full agent chain implementations
* Production-grade prompts
* Full business logic
* Proprietary optimisation layers

## Technology Stack

* Python
* Streamlit
* LangChain
* ChromaDB
* SentenceTransformers
* PyPDF2
* Plotly
* OpenAI API
* Ollama

## Purpose of This Project

This project demonstrates my capability to design and build complete AI systems, including architectural planning, cost-efficient retrieval pipelines, agent-based reasoning, prompt design, and user-facing applications.
It also serves as a supporting evidence artifact for my application under the **Global Talent Visa (OC3 – Significant Technical Contribution)** category.

## Author

Designed and implemented by **Rimjhim (Rémy) Singh**.

---

