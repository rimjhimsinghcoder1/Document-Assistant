import streamlit as st
from sentence_transformers import SentenceTransformer
import chromadb
import PyPDF2
import openai

# --- Initialization ---
st.set_page_config(page_title="Document Assistant Demo", layout="wide")
st.title("AI Document Assistant – Demo Version")

# Local embedding model (safe public version)
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# Vector DB
client = chromadb.Client()
collection = client.create_collection("documents_demo")

# --- Functions ---
def extract_pdf_text(uploaded_file):
    text = ""
    reader = PyPDF2.PdfReader(uploaded_file)
    for page in reader.pages:
        text += page.extract_text() or ""
    return text

def chunk_text(text, chunk_size=1000, overlap=200):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def embed_and_store(chunks):
    vectors = embed_model.encode(chunks, show_progress_bar=False)
    ids = [f"chunk_{i}" for i in range(len(chunks))]
    collection.add(documents=chunks, embeddings=vectors, ids=ids)

def search_chunks(query):
    query_vec = embed_model.encode([query])[0]
    results = collection.query(query_embeddings=[query_vec], n_results=4)
    return results["documents"][0]

def generate_answer(context, question):
    prompt = (
        "Use ONLY the provided context to answer.\n"
        "If the answer is not in the context, say you do not know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\nAnswer:"
    )

    response = openai.ChatCompletion.create(
        model="gpt-3.5-turbo",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1
    )
    return response["choices"][0]["message"]["content"].strip()

def answer_query(question):
    retrieved = search_chunks(question)
    combined_context = "\n\n".join(retrieved)
    return generate_answer(combined_context, question)

# --- UI ---

uploaded_pdf = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded_pdf:
    st.info("Processing document...")
    text = extract_pdf_text(uploaded_pdf)
    chunks = chunk_text(text)
    embed_and_store(chunks)
    st.success("Document processed successfully.")

question = st.text_input("Ask a question about the document:")

if question:
    with st.spinner("Generating answer..."):
        output = answer_query(question)
    st.write("### Response:")
    st.write(output)