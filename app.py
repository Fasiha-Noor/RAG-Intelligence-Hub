
import streamlit as st
import requests
import pymupdf
import chromadb
import torch

from bs4 import BeautifulSoup
from datetime import date
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="RAG Intelligence Hub",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 RAG Intelligence Hub")
st.markdown(
    "An AI-powered Retrieval-Augmented Generation system "
    "for Telecom Websites and UMT Student Handbook."
)

st.divider()

# ---------------- CONFIGURATION ----------------

PDF_PATH = "Handbook Undergraduate Studies 2025-26 050526.pdf"

URLS = [
    "https://www.zong.com.pk/international-roaming",
    "https://www.zong.com.pk/prepaid/packages",
    "https://www.zong.com.pk/contact-us"
]

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 3

# ---------------- LOAD MODELS ----------------

@st.cache_resource(show_spinner="Loading AI models...")
def load_models():

    embedder = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    model_name = "google/flan-t5-small"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    llm = AutoModelForSeq2SeqLM.from_pretrained(
        model_name
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    llm = llm.to(device).eval()

    return embedder, tokenizer, llm, device


# ---------------- TEXT CHUNKING ----------------

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    records = []

    for i, doc in enumerate(documents):

        parts = splitter.split_text(doc["text"])

        for j, part in enumerate(parts):

            records.append({
                "text": part,
                "metadata": {
                    **{
                        k: v for k, v in doc.items()
                        if k != "text"
                    },
                    "chunk_id": f"chunk_{i}_{j}"
                }
            })

    return records


# ---------------- LOAD WEBSITE DATA ----------------

def load_websites():

    documents = []

    for url in URLS:

        try:

            response = requests.get(
                url,
                timeout=25,
                headers={
                    "User-Agent": "Mozilla/5.0"
                }
            )

            response.raise_for_status()

            soup = BeautifulSoup(
                response.text,
                "html.parser"
            )

            for tag in soup([
                "script",
                "style",
                "nav",
                "footer",
                "header",
                "noscript"
            ]):
                tag.decompose()

            content = soup.get_text(
                separator="\n",
                strip=True
            )

            if content.strip():

                documents.append({
                    "text": content,
                    "url": url,
                    "access_date": str(date.today())
                })

        except Exception as e:

            st.warning(f"Could not load {url}: {e}")

    if not documents:
        raise RuntimeError(
            "No website content could be loaded."
        )

    return documents


# ---------------- LOAD PDF DATA ----------------

def load_handbook():

    pdf = pymupdf.open(PDF_PATH)

    documents = []

    for page_number, page in enumerate(pdf):

        content = page.get_text(sort=True).strip()

        if content:

            documents.append({
                "text": content,
                "document_title": "UMT Undergraduate Participants Handbook",
                "edition": "2025-2026",
                "page": page_number + 1
            })

    pdf.close()

    if not documents:
        raise RuntimeError(
            "No readable text found in the PDF."
        )

    return documents


# ---------------- CREATE VECTOR DATABASES ----------------

@st.cache_resource(show_spinner="Building RAG knowledge bases...")

def build_knowledge_bases():

    embedder, tokenizer, llm, device = load_models()

    client = chromadb.EphemeralClient()

    # Load both datasets

    website_docs = load_websites()

    handbook_docs = load_handbook()

    # Split into chunks

    website_chunks = split_documents(website_docs)

    handbook_chunks = split_documents(handbook_docs)

    # Create separate collections

    website_index = client.create_collection(
        name="zong_telecom",
        metadata={"hnsw:space": "cosine"}
    )

    handbook_index = client.create_collection(
        name="umt_handbook",
        metadata={"hnsw:space": "cosine"}
    )

    # Generate embeddings and store data

    for chunks, collection in [
        (website_chunks, website_index),
        (handbook_chunks, handbook_index)
    ]:

        texts = [
            chunk["text"] for chunk in chunks
        ]

        embeddings = embedder.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False
        ).tolist()

        collection.add(
            ids=[
                chunk["metadata"]["chunk_id"]
                for chunk in chunks
            ],
            documents=texts,
            metadatas=[
                chunk["metadata"]
                for chunk in chunks
            ],
            embeddings=embeddings
        )

    return (
        embedder,
        tokenizer,
        llm,
        device,
        website_index,
        handbook_index,
        len(website_chunks),
        len(handbook_chunks)
    )


# ---------------- RETRIEVAL ----------------

def retrieve(question, index, embedder):

    question_vector = embedder.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    results = index.query(
        query_embeddings=[question_vector],
        n_results=min(TOP_K, index.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    passages = []

    for i in range(len(results["documents"][0])):

        passages.append({
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]
        })

    return passages


# ---------------- ANSWER GENERATION ----------------

def generate_answer(
    question,
    passages,
    tokenizer,
    llm,
    device
):

    best_distance = passages[0]["distance"]

    if best_distance > 0.72:
        return "Insufficient evidence found in the indexed sources."

    context = "\n\n".join(
        p["text"] for p in passages
    )

    prompt = (
        "Answer the question using ONLY the given context. "
        "Do not use outside knowledge. "
        "If the context does not contain the answer, "
        "say Insufficient evidence.\n\n"
        f"Context: {context[:3000]}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=512
    ).to(device)

    with torch.no_grad():

        output = llm.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False
        )

    answer = tokenizer.decode(
        output[0],
        skip_special_tokens=True
    )

    return answer


# ---------------- SIDEBAR ----------------

st.sidebar.title("Navigation")

task = st.sidebar.radio(
    "Choose RAG Application",
    [
        "Task 1 - Zong Telecom Websites",
        "Task 2 - UMT Student Handbook"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "This application uses Sentence Transformers, "
    "ChromaDB and FLAN-T5 for retrieval and answer generation."
)

# ---------------- MAIN APPLICATION ----------------

try:

    (
        embedder,
        tokenizer,
        llm,
        device,
        website_index,
        handbook_index,
        website_count,
        handbook_count
    ) = build_knowledge_bases()

    if "history" not in st.session_state:
        st.session_state.history = []

    st.success("RAG knowledge bases are ready!")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Zong Website Chunks",
            website_count
        )

    with col2:
        st.metric(
            "UMT Handbook Chunks",
            handbook_count
        )

    st.divider()

    if task == "Task 1 - Zong Telecom Websites":

        st.header("📡 Zong Telecom Assistant")

        st.write(
            "Ask questions about Zong packages, "
            "international roaming and customer support."
        )

        active_index = website_index

    else:

        st.header("🎓 UMT Handbook Assistant")

        st.write(
            "Ask questions about UMT academic policies, "
            "attendance, scholarships, examinations and more."
        )

        active_index = handbook_index

    question = st.text_input(
        "Enter your question:",
        placeholder="Type your question here..."
    )

    if st.button("🔍 Get Answer", type="primary"):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            with st.spinner(
                "Retrieving evidence and generating answer..."
            ):

                passages = retrieve(
                    question,
                    active_index,
                    embedder
                )

                answer = generate_answer(
                    question,
                    passages,
                    tokenizer,
                    llm,
                    device
                )

            st.subheader("💡 Answer")

            st.write(answer)

            st.subheader("📚 Supporting Evidence")

            for i, passage in enumerate(passages, 1):

                with st.expander(
                    f"Source Passage {i}"
                ):

                    st.write(passage["text"])

                    metadata = passage["metadata"]

                    if "page" in metadata:
                        st.write(
                            f"PDF Page: {metadata['page']}"
                        )

                    if "url" in metadata:
                        st.write(
                            f"Source URL: {metadata['url']}"
                        )

                    st.write(
                        f"Chunk ID: {metadata['chunk_id']}"
                    )

                    st.write(
                        f"Retrieval Distance: {passage['distance']:.4f}"
                    )

            st.session_state.history.append({
                "task": task,
                "question": question,
                "answer": answer
            })

    # ---------------- QUESTION HISTORY ----------------

    st.divider()

    st.subheader("🕘 Question History")

    for item in reversed(st.session_state.history):

        with st.expander(item["question"]):

            st.caption(item["task"])

            st.write(item["answer"])

except Exception as e:

    st.error(f"Application error: {e}")

    st.info(
        "Check that the PDF exists in the repository "
        "and that all required libraries are installed."
    )
