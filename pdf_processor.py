from langchain_text_splitters import RecursiveCharacterTextSplitter
import pypdf

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)


def process_pdf(pdf_file, filename):
  reader = pypdf.PdfReader(pdf_file)
  docs, metadatas, ids = [], [], []

  for page_num, page in enumerate(reader.pages, start=1):
    text = page.extract_text() or ""
    for i, chunk in enumerate(splitter.split_text(text)):
      docs.append(chunk)
      metadatas.append({"source": filename, "page": page_num})
      ids.append(f"{filename}_p{page_num}_c{i}")

  return docs, metadatas, ids
