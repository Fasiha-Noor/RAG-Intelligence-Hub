import os
from pathlib import Path
from datetime import date
from functools import lru_cache

import gradio as gr
import requests
import pymupdf
import chromadb
import torch


from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# ============================================================
# RAG INTELLIGENCE HUB — Hugging Face Gradio + ZeroGPU
# Tasks:
#   1. Zong Telecom Websites
#   2. UMT Undergraduate Participants' Handbook
# ============================================================

APP_DIR = Path(__file__).resolve().parent
PDF_PATH = APP_DIR / "Handbook Undergraduate Studies 2025-26 050526.pdf"

URLS = [
    "https://www.zong.com.pk/international-roaming",
    "https://www.zong.com.pk/prepaid/packages",
    "https://www.zong.com.pk/contact-us",
]

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GENERATION_MODEL = "google/flan-t5-small"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 3
MAX_DISTANCE = 0.72

# Keep the vector database alive for this Space process.
CHROMA_CLIENT = chromadb.EphemeralClient()


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for doc_index, doc in enumerate(documents):
        parts = splitter.split_text(doc["text"])
        for part_index, part in enumerate(parts):
            metadata = {
                key: value
                for key, value in doc.items()
                if key != "text"
            }
            metadata["chunk_id"] = f"chunk_{doc_index}_{part_index}"
            chunks.append({"text": part, "metadata": metadata})

    return chunks


def load_websites():
    documents = []

    for url in URLS:
        try:
            response = requests.get(
                url,
                timeout=25,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            response.raise_for_status()

            soup = BeautifulSoup(response.text, "html.parser")
            for tag in soup(
                ["script", "style", "nav", "footer", "header", "noscript"]
            ):
                tag.decompose()

            content = soup.get_text(separator="\n", strip=True)
            if content:
                documents.append(
                    {
                        "text": content,
                        "url": url,
                        "access_date": str(date.today()),
                    }
                )
            else:
                print(f"Warning: no readable text found at {url}")

        except Exception as exc:
            print(f"Warning: could not load {url}: {exc}")

    if not documents:
        raise RuntimeError(
            "Could not load content from any Zong website. "
            "Please try restarting the Space."
        )

    return documents


def load_handbook():
    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"Required PDF not found: {PDF_PATH.name}. "
            "Upload this PDF to the root of your Hugging Face/GitHub repository."
        )

    documents = []
    with pymupdf.open(PDF_PATH) as pdf:
        for page_number, page in enumerate(pdf):
            content = page.get_text(sort=True).strip()
            if content:
                documents.append(
                    {
                        "text": content,
                        "document_title": "UMT Undergraduate Participants Handbook",
                        "edition": "2025-2026",
                        "page": page_number + 1,
                    }
                )

    if not documents:
        raise RuntimeError("No readable text was found in the UMT handbook PDF.")

    return documents


@lru_cache(maxsize=1)
def load_models():
    """Load both models on CPU; move the generation model to ZeroGPU only per request."""
    embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    tokenizer = AutoTokenizer.from_pretrained(GENERATION_MODEL)
    llm = AutoModelForSeq2SeqLM.from_pretrained(GENERATION_MODEL)
    llm.to("cpu")
    llm.eval()
    return embedder, tokenizer, llm


@lru_cache(maxsize=1)
def build_knowledge_bases():
    embedder, _, _ = load_models()

    website_docs = load_websites()
    handbook_docs = load_handbook()

    website_chunks = split_documents(website_docs)
    handbook_chunks = split_documents(handbook_docs)

    website_index = CHROMA_CLIENT.get_or_create_collection(
        name="zong_telecom",
        metadata={"hnsw:space": "cosine"},
    )
    handbook_index = CHROMA_CLIENT.get_or_create_collection(
        name="umt_handbook",
        metadata={"hnsw:space": "cosine"},
    )

    for chunks, collection in [
        (website_chunks, website_index),
        (handbook_chunks, handbook_index),
    ]:
        # Avoid duplicate inserts if the function is called again in this process.
        if collection.count() == 0 and chunks:
            texts = [chunk["text"] for chunk in chunks]
            embeddings = embedder.encode(
                texts,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).tolist()

            collection.add(
                ids=[chunk["metadata"]["chunk_id"] for chunk in chunks],
                documents=texts,
                metadatas=[chunk["metadata"] for chunk in chunks],
                embeddings=embeddings,
            )

    return (
        website_index,
        handbook_index,
        website_index.count(),
        handbook_index.count(),
    )


def retrieve(question, index, embedder):
    total = index.count()
    if total == 0:
        return []

    question_vector = embedder.encode(
        question,
        normalize_embeddings=True,
    ).tolist()

    results = index.query(
        query_embeddings=[question_vector],
        n_results=min(TOP_K, total),
        include=["documents", "metadatas", "distances"],
    )

    passages = []
    if not results.get("documents") or not results["documents"][0]:
        return passages

    for i, text in enumerate(results["documents"][0]):
        passages.append(
            {
                "text": text,
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            }
        )

    return passages


@spaces.GPU(duration=120)
def answer_question(question, task):
    """This decorated function is the GPU entry point required by ZeroGPU."""
    question = (question or "").strip()
    if not question:
        return "Please enter a question.", "No evidence to display."

    embedder, tokenizer, llm = load_models()
    website_index, handbook_index, _, _ = build_knowledge_bases()

    if task == "Task 1 - Zong Telecom Websites":
        active_index = website_index
    else:
        active_index = handbook_index

    passages = retrieve(question, active_index, embedder)

    if not passages:
        return (
            "Insufficient evidence found in the indexed sources.",
            "No source passages were retrieved.",
        )

    if passages[0]["distance"] > MAX_DISTANCE:
        evidence = format_evidence(passages)
        return "Insufficient evidence found in the indexed sources.", evidence

    context = "\n\n".join(passage["text"] for passage in passages)
    prompt = (
        "Answer the question using ONLY the given context. "
        "Do not use outside knowledge. "
        "If the context does not contain the answer, say "
        "'Insufficient evidence'.\n\n"
        f"Context: {context[:3000]}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )

    # ZeroGPU grants GPU access only while this decorated function is running.
    use_gpu = torch.cuda.is_available()
    device = "cuda" if use_gpu else "cpu"

    try:
        llm.to(device)
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(device)

        with torch.inference_mode():
            output = llm.generate(
                **inputs,
                max_new_tokens=120,
                do_sample=False,
            )

        answer = tokenizer.decode(output[0], skip_special_tokens=True).strip()
    finally:
        # Return the cached model to CPU after each request.
        if use_gpu:
            llm.to("cpu")
            torch.cuda.empty_cache()

    if not answer:
        answer = "Insufficient evidence found in the indexed sources."

    return answer, format_evidence(passages)


def format_evidence(passages):
    if not passages:
        return "No evidence was retrieved."

    sections = []
    for number, passage in enumerate(passages, start=1):
        metadata = passage["metadata"]
        details = [
            f"**Source Passage {number}**",
            passage["text"],
        ]

        if "page" in metadata:
            details.append(f"PDF page: {metadata['page']}")
        if "url" in metadata:
            details.append(f"Source URL: {metadata['url']}")

        details.append(f"Chunk ID: {metadata.get('chunk_id', 'N/A')}")
        details.append(f"Retrieval distance: {passage['distance']:.4f}")
        sections.append("\n\n".join(details))

    return "\n\n---\n\n".join(sections)


def respond(question, task, history):
    try:
        answer, evidence = answer_question(question, task)
        history = history or []
        history.append(
            {
                "task": task,
                "question": question,
                "answer": answer,
            }
        )

        history_text = "\n\n".join(
            f"**{item['task']}**\n\n"
            f"**Q:** {item['question']}\n\n"
            f"**A:** {item['answer']}"
            for item in reversed(history[-10:])
        )
        return answer, evidence, history_text, history, ""

    except Exception as exc:
        error = f"Application error: {type(exc).__name__}: {exc}"
        return error, "Evidence could not be generated.", "", history or [], ""


def show_status():
    try:
        _, _, website_count, handbook_count = build_knowledge_bases()
        return (
            "Knowledge bases are ready.\n\n"
            f"- Zong website chunks: **{website_count}**\n"
            f"- UMT handbook chunks: **{handbook_count}**"
        )
    except Exception as exc:
        return (
            f"**Setup error:** {type(exc).__name__}: {exc}\n\n"
            "Check that the handbook PDF is present in the repository "
            "and that the Space has finished installing requirements."
        )


with gr.Blocks(title="RAG Intelligence Hub", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # 🤖 RAG Intelligence Hub
        An AI-powered Retrieval-Augmented Generation system for Zong Telecom
        websites and the UMT Undergraduate Participants' Handbook.

        Select a knowledge base, ask a question, and review the supporting evidence.
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            task_dropdown = gr.Dropdown(
                choices=[
                    "Task 1 - Zong Telecom Websites",
                    "Task 2 - UMT Student Handbook",
                ],
                value="Task 1 - Zong Telecom Websites",
                label="Choose RAG Application",
            )
            question_box = gr.Textbox(
                label="Enter your question",
                placeholder="Type your question here...",
                lines=3,
            )
            submit_button = gr.Button("🔍 Get Answer", variant="primary")
            clear_button = gr.Button("Clear question")

        with gr.Column(scale=2):
            answer_box = gr.Markdown()
            with gr.Accordion("📚 Supporting Evidence", open=True):
                evidence_box = gr.Markdown()

    with gr.Accordion("🕘 Question History", open=False):
        history_box = gr.Markdown()
    history_state = gr.State([])

    status_box = gr.Markdown("Knowledge bases will load when the first question is submitted.")

    submit_button.click(
        fn=respond,
        inputs=[question_box, task_dropdown, history_state],
        outputs=[answer_box, evidence_box, history_box, history_state, question_box],
    )
    question_box.submit(
        fn=respond,
        inputs=[question_box, task_dropdown, history_state],
        outputs=[answer_box, evidence_box, history_box, history_state, question_box],
    )
    clear_button.click(
        fn=lambda: ("",),
        inputs=[],
        outputs=[question_box],
    )
    demo.load(fn=show_status, inputs=[], outputs=[status_box])


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=port
    )
