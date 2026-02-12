import streamlit as st
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Private Knowledge Q&A", layout="wide")
st.title("📚 Private Knowledge Q&A")

# Load local embedding model (FREE)
model = SentenceTransformer("all-MiniLM-L6-v2")

documents = []
embeddings_list = []

uploaded_files = st.file_uploader(
    "Upload text files",
    accept_multiple_files=True,
    type=["txt"]
)

if uploaded_files:
    for file in uploaded_files:
        text = file.read().decode("utf-8")
        documents.append(text)

    embeddings_list = model.encode(documents)

    dim = embeddings_list.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings_list).astype("float32"))

    st.session_state["docs"] = documents
    st.session_state["index"] = index

    st.success("Documents indexed successfully!")

    st.subheader("📄 Uploaded Documents")

for file in uploaded_files:
    st.write("-", file.name)


question = st.text_input("Ask a question about your documents:")

if question:
    if "index" not in st.session_state:
        st.warning("⚠️ Please upload documents first!")
        st.stop()

    q_embed = model.encode([question])

    D, I = st.session_state["index"].search(
        np.array(q_embed).astype("float32"), k=1
    )

    context = st.session_state["docs"][I[0][0]]

    st.subheader("📌 Retrieved Context")
    st.write(context)

    # Simple answer generation (extractive)
    st.subheader("✅ Answer")
    st.write(context)
