from llm_service import GeminiService
from pdf_processor import process_pdf
import streamlit as st
from vector_store import VectorStore

st.set_page_config(page_title="PDF RAG Assistant", page_icon="📚")
st.title("📚 Chat with Your PDFs")


@st.cache_resource
def load_services():
  return VectorStore(), GeminiService()


db, llm = load_services()

# --- Sidebar: Upload PDFs ---
with st.sidebar:
  st.header("📂 Upload PDFs")
  uploaded_files = st.file_uploader(
      "Choose PDF files", type="pdf", accept_multiple_files=True
  )

  if st.button("Process & Save to DB") and uploaded_files:
    with st.spinner("Processing PDFs..."):
      total_added = 0
      for pdf_file in uploaded_files:
        docs, metadatas, ids = process_pdf(pdf_file, pdf_file.name)
        db.add_documents(docs, metadatas, ids)
        total_added += len(docs)
      st.success(f"Added {total_added} chunks!")

  st.divider()
  st.caption(f"📊 Total chunks in DB: **{db.count()}**")

# --- Main Area: Chat ---
if "messages" not in st.session_state:
  st.session_state.messages = []

for msg in st.session_state.messages:
  with st.chat_message(msg["role"]):
    st.markdown(msg["content"])

if question := st.chat_input("Ask a question about your PDFs..."):
  st.session_state.messages.append({"role": "user", "content": question})
  with st.chat_message("user"):
    st.markdown(question)

  with st.chat_message("assistant"):
    with st.spinner("Thinking..."):
      if db.count() == 0:
        answer = "⚠️ Please upload and process a PDF in the sidebar first!"
      else:
        matches = db.search(question, top_k=3)
        answer = llm.generate_answer(question, matches)

    st.markdown(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
