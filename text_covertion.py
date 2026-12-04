import PyPDF2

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


pages = extract_pages(
    "/Users/shashankv/Downloads/rag_bot/ML-II Module 5 Notes.pdf"
)
chunks = chunk_page_data(pages, chunk_size=500, overlap=50)

print(f"Total chunks: {len(chunks)}")
print(chunks[:2])
