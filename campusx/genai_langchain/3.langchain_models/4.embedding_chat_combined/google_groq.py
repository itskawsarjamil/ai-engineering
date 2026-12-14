import numpy as np
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

# 1. Embedding model
embedding = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

# 2. Groq LLM
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

# 3. Documents
documents = [
    "Dhaka is the capital of Bangladesh.",
    "Bangladesh gained independence in 1971.",
    "Comilla is a city in Bangladesh.",
]
query = "When did Bangladesh become independent?"

# 4. Generate embeddings
doc_embeddings = embedding.embed_documents(documents, task_type="RETRIEVAL_DOCUMENT")

query_embedding = embedding.embed_query(query, task_type="RETRIEVAL_QUERY")

# 5. Similarity calculation
scores = cosine_similarity(
    np.asarray([query_embedding], dtype=np.float32),
    np.asarray(doc_embeddings, dtype=np.float32),
)[0]

# 6. Retrieve most relevant document
index = np.argmax(scores)
retrieved_document = documents[index]

print("Retrieved document:", retrieved_document)
print("Similarity:", scores[index])

# 7. Generate answer using Groq
prompt = f"""
Answer the question using ONLY the provided context.

If the answer is not available in the context,
say "I don't have enough information."

Context:
{retrieved_document}

Question:
{query}

Answer:
"""

response = llm.invoke(prompt)

print("\nFinal Answer:")
print(response.content)
