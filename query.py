import os
import chromadb
from dotenv import load_dotenv
from google import genai

load_dotenv()

client_db = chromadb.PersistentClient(
    path="/Users/shashankv/Downloads/rag_bot/chroma_ml_db"
)
collection = client_db.get_collection(name="all_documents")

ai_client = genai.Client()

while True:
  question = input("\nAsk a question (or type 'exit' to quit): ")
  if question.lower() == "exit":
    break

  results = collection.query(query_texts=[question], n_results=3)

  context_parts = []
  for doc, meta in zip(results["documents"][0], results["metadatas"][0]):
    context_parts.append(f"[Source: {meta['source']}, Page {meta['page']}]\n{doc}")
  context = "\n\n".join(context_parts)

  prompt = f"""You are a helpful study assistant. Answer the user's question using ONLY the context provided below. 
    Cite the source file name and page number in your answer. If the answer isn't in the context, say "I couldn't find that in your notes."

    Context:
    {context}

    Question: {question}
    """

  response = ai_client.models.generate_content(
      model="gemini-2.5-flash", contents=prompt
  )

  print("\n🤖 Gemini Answer:")
  print(response.text)
