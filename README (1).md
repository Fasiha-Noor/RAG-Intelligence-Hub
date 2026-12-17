# RAG Intelligence Hub

A Retrieval-Augmented Generation (RAG) application that answers questions using information retrieved from two knowledge sources:

1. **Zong Telecom website content** — international roaming, prepaid packages, and contact information.
2. **UMT Student Handbook PDF** — student-related information extracted from the uploaded handbook.

The application uses semantic search to retrieve relevant text passages, then generates an answer grounded in those passages. Supporting evidence is displayed with the answer.

## Features

- Two selectable knowledge-base tasks.
- Website content extraction using `requests` and `BeautifulSoup`.
- PDF text extraction using PyMuPDF.
- Text chunking with overlap using LangChain text splitters.
- Semantic embeddings using Sentence Transformers (`all-MiniLM-L6-v2`).
- Vector retrieval using ChromaDB.
- Answer generation using `google/flan-t5-small`.
- Supporting passages and source details displayed in the interface.
- Gradio web interface suitable for Hugging Face Spaces.

## Project Structure

```text
RAG-Intelligence-Hub/
├── app.py
├── requirements.txt
├── README.md
└── Handbook Undergraduate Studies 2025-26 050526.pdf
```

The PDF must be uploaded to the same directory as `app.py`. The application looks for a PDF file in the Space repository and prefers a filename containing `handbook`.

## Technologies Used

- Python
- Gradio
- Sentence Transformers
- ChromaDB
- Hugging Face Transformers
- FLAN-T5 Small
- LangChain Text Splitters
- BeautifulSoup
- Requests
- PyMuPDF

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Fasiha-Noor/RAG-Intelligence-Hub.git
cd RAG-Intelligence-Hub
```

### 2. Install dependencies

It is recommended to use a virtual environment.

```bash
python -m venv .venv
```

Activate it:

**Windows**
```bash
.venv\Scripts\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install the packages:

```bash
pip install -r requirements.txt
```

### 3. Add the handbook PDF

Place the UMT Student Handbook PDF in the project folder, beside `app.py`.

### 4. Start the application

```bash
python app.py
```

Open the local Gradio URL printed in the terminal.

## Use the Application

1. Open the application.
2. Select **Task 1 — Zong Telecom Websites** or **Task 2 — UMT Student Handbook**.
3. Enter a question related to the selected source.
4. Click **Get Answer**.
5. Review the generated answer and expand **Supporting Evidence and Citations** to inspect retrieved passages.

For example, for Task 1 you can ask:

> How can I activate international roaming?

For Task 2, ask a question whose answer is contained in the uploaded UMT handbook.

## Hugging Face Spaces Deployment

This repository is configured for a **Gradio** Hugging Face Space.

1. Create a new Space and select **Gradio** as the SDK.
2. Upload `app.py`, `requirements.txt`, and the UMT handbook PDF.
3. Wait for the Space to build.
4. Open the **App** tab and test both tasks.
5. If the build fails, inspect the **Logs** tab for the error.

The first launch can take time because Python packages and AI models may need to be downloaded.

## Important Notes and Limitations

- The application requires an internet connection to retrieve the configured Zong webpages and download the AI models on first use.
- Website content may change over time. Answers reflect the content available when the application builds its knowledge base.
- The UMT handbook PDF must contain extractable text. Scanned pages without a text layer may require OCR before they can be searched.
- The current ChromaDB client uses an in-memory database. The knowledge bases are rebuilt when the application process starts; they are not persisted between restarts.
- The answer generator is a small model and may produce incomplete answers. Always review the supporting evidence.
- If relevant evidence is not retrieved, the application is designed to report that sufficient evidence was not found rather than intentionally answering from unrelated information.
- Free Hugging Face hardware has resource and startup-time limits. Model loading may be slow or may fail if available memory is insufficient.

## License

This project is provided for educational and academic purposes. Check the licenses and terms of use of the referenced websites, datasets, and pre-trained models before redistributing their content or using the application commercially.
