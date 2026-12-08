import os
from flask import Flask, request, jsonify
from dotenv import load_dotenv
from time import time
from PyPDF2 import PdfReader
from openai import OpenAI

# Load environment variables from .env file
load_dotenv()

from flask_cors import CORS

from flask import send_from_directory

app = Flask(__name__)
CORS(app)

# Initialize OpenAI client with API key from environment
api_key = os.getenv('OPENAI_API_KEY')
client = OpenAI(api_key=api_key) if api_key else None

PDF_PATH = r"Leave-Policy-India.pdf"

import re
import chromadb

# Read PDF content once
reader = PdfReader(PDF_PATH)
texts = []
for page in reader.pages:
    texts.append(page.extract_text() or "")
full_text = "\n".join(texts)

# Chunking text function
chunk_size = 200  # words
chunk_overlap = 100  # words

# Split text into words
words = re.findall(r"\w+", full_text)

chunks = []
start = 0
while start < len(words):
    end = min(start + chunk_size, len(words))
    chunk = " ".join(words[start:end])
    chunks.append(chunk)
    start += chunk_size - chunk_overlap

# Initialize Chroma in-memory
client_chroma = chromadb.Client()
collection = client_chroma.get_or_create_collection("leave_policy")

# Embed chunks and store in Chroma
for i, chunk in enumerate(chunks):
    # Use OpenAI embedding model (text-embedding-3-large)
    embedding_resp = client.embeddings.create(input=[chunk], model="text-embedding-3-large")
    embedding = embedding_resp.data[0].embedding
    collection.add(ids=[str(i)], embeddings=[embedding], documents=[chunk])

@app.route('/')
def serve_frontend():
    return send_from_directory('.', 'leave_policy_agent.html')

@app.route('/api/ask', methods=['POST'])
def ask_question():
    if not client or not collection:
        return jsonify({'error': 'Configuration error'}), 500
    data = request.json
    question = data.get('question', '').strip()
    if not question:
        return jsonify({'error': 'Question is required'}), 400

    start_time = time()

    # Embed user query
    query_embedding_resp = client.embeddings.create(input=[question], model="text-embedding-3-large")
    query_embedding = query_embedding_resp.data[0].embedding

    # Retrieve top 3 nearest chunks
    results = collection.query(query_embeddings=[query_embedding], n_results=3)
    matched_texts = results.documents[0]

    # Compose prompted context from matched chunks
    context = "\n---\n".join(matched_texts)

    prompt = ("Use the following leave policy document excerpts to answer precisely. "
              "If answer not present, reply with connecting to HR email hr@uplindia.co.in.\n\n" +
              f"Document excerpts:\n{context}\n\nQuestion: {question}\nAnswer:")

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=256,
        temperature=0,
        n=1
    )

    end_time = time()

    message = response.choices[0].message.content.strip()
    usage = response.usage

    time_taken = round((end_time - start_time) * 1000, 2)
    tokens_used = usage.total_tokens
    cost = (tokens_used * 0.0004)  # Pricing example

    return jsonify({
        "answer": message,
        "summary": {
            "timeTakenMs": time_taken,
            "tokensUsed": tokens_used,
            "cost": round(cost, 5)
        }
    })


if __name__ == '__main__':
    app.run(debug=True, port=5000)
