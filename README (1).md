---
title: RAG Intelligence Hub
emoji: 🤖
colorFrom: blue
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
---

# RAG Intelligence Hub

A Retrieval-Augmented Generation application with two knowledge bases:

1. Zong Telecom website information
2. UMT Undergraduate Participants' Handbook (2025–2026)

## Models and technologies

- Embeddings: `sentence-transformers/all-MiniLM-L6-v2`
- Language model: `google/flan-t5-small`
- Vector database: ChromaDB
- Interface: Gradio
- GPU execution: Hugging Face ZeroGPU (`spaces.GPU`)

## Required handbook file

Keep `Handbook Undergraduate Studies 2025-26 050526.pdf` in the repository root, alongside `app.py`.

## Deployment

This Space uses the Gradio SDK. The Space hardware should be configured as ZeroGPU where available.
