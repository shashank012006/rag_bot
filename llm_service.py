import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

# Always load .env from the exact same folder as llm_service.py
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)


class GeminiService:

  def __init__(self, model="gemini-2.5-flash"):
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
      raise ValueError(f"GEMINI_API_KEY not found in {env_path}")

    self.client = genai.Client(api_key=api_key)
    self.model = model

  def generate_answer(self, question, retrieved_chunks):
    context_parts = [
        f"[Source: {meta['source']}, Page {meta['page']}]\n{doc}"
        for doc, meta in retrieved_chunks
    ]
    context = "\n\n".join(context_parts)

    prompt = f"""You are a helpful study assistant. Answer the user's question using ONLY the context provided below. 
Cite the source file name and page number in your answer. If the answer isn't in the context, say "I couldn't find that in your notes."

Context:
{context}

Question: {question}
"""
    response = self.client.models.generate_content(
        model=self.model, contents=prompt
    )
    return response.text
