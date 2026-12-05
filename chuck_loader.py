import os
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pypdf

client = chromadb.PersistentClient(
    path="/Users/shashankv/Downloads/rag_bot/chroma_ml_db"
)
collection = client.get_or_create_collection(name="all_documents")
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)


def add_pdf(pdf_path):
  filename = os.path.basename(pdf_path)  
  reader = pypdf.PdfReader(pdf_path)
  docs, metadatas, ids = [], [], []

  for page_num, page in enumerate(reader.pages, start=1):
    text = page.extract_text() or ""
    for i, chunk in enumerate(splitter.split_text(text)):
      docs.append(chunk)
      metadatas.append({"source": filename, "page": page_num})
      ids.append(f"{filename}_p{page_num}_c{i}")

  collection.upsert(ids=ids, documents=docs, metadatas=metadatas)
  print(f"Saved {len(docs)} chunks from '{filename}'!")
  print(f"Total chunks in database: {collection.count()}")


if __name__ == "__main__":
  path = input("Enter the full path to your PDF: ").strip().strip("'\"")
  add_pdf(path)
