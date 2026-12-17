import os
import glob
from datetime import date
from functools import lru_cache

import gradio as gr
import requests
import fitz
import chromadb
import torch

from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# ---------------- CONFIGURATION ----------------

URLS = [
    "https://www.zong.com.pk/international-roaming",
    "https://www.zong.com.pk/prepaid/packages",
    "https://www.zong.com.pk/contact-us",
]

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 3
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
GENERATION_MODEL = "google/flan-t5-small"


# ---------------- MODEL LOADING ----------------

@lru_cache(maxsize=1)
def load_models():
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(GENERATION_MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(GENERATION_MODEL)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    return embedder, tokenizer, model, device


# ---------------- DOCUMENT LOADING ----------------

def load_websites():
    documents = []

    for url in URLS:
        try:
            response = requests.get(
                url,
                timeout=25,
                headers={"User-Agent": "Mozilla/5.0"}
            )
            response.raise_for_status()

            soup = BeautifulSoup(response.text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer",
                             "header", "noscript"]):
                tag.decompose()

            content = soup.get_text(separator="\n", strip=True)
            if content:
                documents.append({
                    "text": content,
                    "url": url,
                    "access_date": str(date.today()),
                    "source": "Zong Website",
                })
        except Exception as exc:
            print(f"Website loading warning for {url}: {exc}")

    return documents


def find_handbook_pdf():
    # Put the UMT handbook PDF in the same Space repository as app.py.
    pdf_files = glob.glob("*.pdf")
    if not pdf_files:
        raise FileNotFoundError(
            "UMT handbook PDF was not found. Upload the PDF to the Space "
            "repository beside app.py."
        )

    # Prefer a filename containing 'handbook' if more than one PDF exists.
    for filename in pdf_files:
        if "handbook" in os.path.basename(filename).lower():
            return filename
    return pdf_files[0]


def load_handbook():
    pdf_path = find_handbook_pdf()
    documents = []

    with fitz.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            content = page.get_text(sort=True).strip()
            if content:
                documents.append({
                    "text": content,
                    "document_title": os.path.basename(pdf_path),
                    "edition": "2025-2026",
                    "page": page_number,
                    "source": "UMT Student Handbook",
                })

    if not documents:
        raise RuntimeError("No readable text was found in the UMT handbook PDF.")

    return documents


# ---------------- CHUNKING AND VECTOR INDEX ----------------

def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    records = []
    for doc_number, doc in enumerate(documents):
        for chunk_number, part in enumerate(splitter.split_text(doc["text"])):
            metadata = {key: value for key, value in doc.items() if key != "text"}
            metadata["chunk_id"] = f"chunk_{doc_number}_{chunk_number}"
            records.append({"text": part, "metadata": metadata})

    return records


def create_collection(client, name, chunks, embedder):
    if not chunks:
        raise RuntimeError(f"No text chunks were created for {name}.")

    collection = client.create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )

    texts = [item["text"] for item in chunks]
    embeddings = embedder.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()

    collection.add(
        ids=[item["metadata"]["chunk_id"] for item in chunks],
        documents=texts,
        metadatas=[item["metadata"] for item in chunks],
        embeddings=embeddings,
    )
    return collection, len(chunks)


@lru_cache(maxsize=1)
def build_knowledge_bases():
    embedder, tokenizer, model, device = load_models()
    client = chromadb.EphemeralClient()

    website_docs = load_websites()
    handbook_docs = load_handbook()

    website_chunks = split_documents(website_docs)
    handbook_chunks = split_documents(handbook_docs)

    website_index, website_count = create_collection(
        client, "zong_telecom", website_chunks, embedder
    )
    handbook_index, handbook_count = create_collection(
        client, "umt_handbook", handbook_chunks, embedder
    )

    return (
        embedder, tokenizer, model, device,
        website_index, handbook_index,
        website_count, handbook_count,
    )


# ---------------- RETRIEVAL ----------------

def retrieve(question, collection, embedder):
    if collection.count() == 0:
        return []

    question_vector = embedder.encode(
        question,
        normalize_embeddings=True,
    ).tolist()

    results = collection.query(
        query_embeddings=[question_vector],
        n_results=min(TOP_K, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    passages = []
    for index, text in enumerate(results["documents"][0]):
        passages.append({
            "text": text,
            "metadata": results["metadatas"][0][index],
            "distance": results["distances"][0][index],
        })
    return passages


# ---------------- ANSWER GENERATION ----------------

def generate_answer(question, passages, tokenizer, model, device):
    if not passages:
        return "Insufficient evidence found in the indexed sources."

    if passages[0]["distance"] > 0.72:
        return "Insufficient evidence found in the indexed sources."

    context = "\n\n".join(item["text"] for item in passages)
    prompt = (
        "Answer the question using ONLY the context below. "
        "Do not use outside knowledge. If the context does not contain "
        "the answer, say: Insufficient evidence.\n\n"
        f"Context: {context[:3000]}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512,
    ).to(device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False,
        )

    return tokenizer.decode(output[0], skip_special_tokens=True).strip()


# ---------------- GRADIO INTERFACE ----------------

def answer_question(task, question):
    if not question or not question.strip():
        return "Please enter a question first.", "", "Waiting for a question."

    try:
        (
            embedder, tokenizer, model, device,
            website_index, handbook_index,
            website_count, handbook_count,
        ) = build_knowledge_bases()

        if task == "Task 1 — Zong Telecom Websites":
            active_index = website_index
            indexed_count = website_count
        else:
            active_index = handbook_index
            indexed_count = handbook_count

        passages = retrieve(question.strip(), active_index, embedder)
        answer = generate_answer(
            question.strip(), passages, tokenizer, model, device
        )

        evidence_parts = []
        for number, passage in enumerate(passages, start=1):
            metadata = passage["metadata"]
            source = metadata.get("url") or metadata.get("document_title", "UMT Handbook")
            page = metadata.get("page")
            citation = f"Page: {page}" if page else f"Source: {source}"

            evidence_parts.append(
                f"**Passage {number}**\n\n"
                f"{passage['text']}\n\n"
                f"_{citation} · Chunk: {metadata.get('chunk_id', 'N/A')} "
                f"· Distance: {passage['distance']:.4f}_"
            )

        evidence = "\n\n---\n\n".join(evidence_parts) if evidence_parts else (
            "No supporting passages were retrieved."
        )

        status = (
            f"Knowledge base ready · {indexed_count} chunks indexed · "
            f"Device: {device}"
        )
        return answer, evidence, status

    except Exception as exc:
        return (
            "The application could not process this question.",
            f"**Error details:** {str(exc)}",
            "Please check the Space logs and confirm that the PDF is uploaded.",
        )


with gr.Blocks(theme=gr.themes.Soft(), title="RAG Intelligence Hub") as demo:
    gr.Markdown(
        """
        # 🤖 RAG Intelligence Hub
        ### Retrieval-Augmented Generation for Zong Telecom and UMT Student Handbook

        Ask questions and receive answers grounded in the indexed documents,
        with supporting passages and source details.
        """
    )

    with gr.Row():
        task = gr.Radio(
            choices=[
                "Task 1 — Zong Telecom Websites",
                "Task 2 — UMT Student Handbook",
            ],
            value="Task 1 — Zong Telecom Websites",
            label="Select Assignment Task",
        )

    question = gr.Textbox(
        label="Your question",
        placeholder="For example: How can I activate international roaming?",
        lines=2,
    )

    submit = gr.Button("🔍 Get Answer", variant="primary")

    answer = gr.Markdown(label="Answer")
    status = gr.Markdown("Application will initialize when you submit your first question.")

    with gr.Accordion("📚 Supporting Evidence and Citations", open=True):
        evidence = gr.Markdown("Retrieved source passages will appear here.")

    submit.click(
        fn=answer_question,
        inputs=[task, question],
        outputs=[answer, evidence, status],
    )
    question.submit(
        fn=answer_question,
        inputs=[task, question],
        outputs=[answer, evidence, status],
    )

    gr.Markdown(
        """
        ---
        **Models and tools:** Sentence Transformers · ChromaDB · FLAN-T5 · Gradio

        **Note:** Answers are based on the indexed sources. If relevant evidence
        is not found, the system reports insufficient evidence.
        """
    )


if __name__ == "__main__":
    demo.launch()
