import PyPDF2
from sentence_transformers import SentenceTransformer

def extract_pages(pdf_path):
  pages_data = []
  with open(pdf_path, "rb") as file:
    reader = PyPDF2.PdfReader(file)
    for page_num, page in enumerate(reader.pages, start=1):  
      txt = page.extract_text() or ""
      pages_data.append({"page": page_num, "text": txt})
  return pages_data


def chunk_page_data(pages_data, chunk_size=500, overlap=50):
  chunks = []
  step = chunk_size - overlap

  for item in pages_data:
    words = item["text"].split()
    for i in range(0, len(words), step):
      chunk_text = " ".join(words[i : i + chunk_size])
      if chunk_text:
        chunks.append({"page": item["page"], "text": chunk_text})

  return chunks

model = SentenceTransformer("all-MiniLM-L6-v2")

def embed_chunks(chunks):
  texts = [chunk["text"] for chunk in chunks]

  embeddings = model.encode(texts, show_progress_bar=True)

  embedded_data = []
  for chunk, vector in zip(chunks, embeddings):
    embedded_data.append({
        "page": chunk["page"],
        "text": chunk["text"],
        "embedding": vector.tolist(),  
    })

  return embedded_data

pages = extract_pages(
    "/Users/shashankv/Downloads/rag_bot/ML-II Module 5 Notes.pdf"
)
chunks = chunk_page_data(pages, chunk_size=500, overlap=50)

print(f"Total chunks: {len(chunks)}")
print(chunks[:2])

embedded_chunks = embed_chunks(chunks)

print(f"Total embedded chunks: {len(embedded_chunks)}")
print(f"Page: {embedded_chunks[0]['page']}")
print(f"Vector length: {len(embedded_chunks[0]['embedding'])}")
print(f"Sample vector values: {embedded_chunks[0]['embedding'][:5]}")
      
