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
  for item in pages_data:
    page_num = item["page"]
    text = " ".join(item["text"].split())
    text_len = len(text)
    start = 0

    while start < text_len:
      end = start + chunk_size
      if end < text_len:
        last_space = text.rfind(" ", start, end)

        if last_space != -1 and last_space > start:
          end = last_space

      chunk_text = text[start:end].strip()
      if chunk_text:
        chunks.append({"page": page_num, "text": chunk_text})

      if end >= text_len:
        break

      next_start = max(start + 1, end - overlap)
      next_space = text.find(" ", next_start, end)
      if next_space != -1:
        start = next_space + 1
      else:
        start = next_start

  return chunks


pages = extract_pages(
    "/Users/shashankv/Downloads/rag_bot/ML-II Module 5 Notes.pdf"
)
chunks = chunk_page_data(pages, chunk_size=500, overlap=50)

print(f"Total chunks: {len(chunks)}")
print(chunks[:2])
