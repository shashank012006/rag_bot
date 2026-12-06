import chromadb

DB_PATH = "/Users/shashankv/Downloads/rag_bot/chroma_ml_db"


class VectorStore:

  def __init__(self, collection_name="all_documents"):
    self.client = chromadb.PersistentClient(path=DB_PATH)
    self.collection = self.client.get_or_create_collection(name=collection_name)

  def add_documents(self, docs, metadatas, ids):
    if docs:
      self.collection.upsert(ids=ids, documents=docs, metadatas=metadatas)

  def search(self, query, top_k=3):
    results = self.collection.query(query_texts=[query], n_results=top_k)
    return zip(results["documents"][0], results["metadatas"][0])

  def count(self):
    return self.collection.count()
