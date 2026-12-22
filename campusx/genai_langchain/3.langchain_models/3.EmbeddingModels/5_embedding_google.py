import numpy as np
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

# Initialize embedding model
embedding = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001", output_dimensionality=32
)

documents = [
    "Dhaka is the capital of Bangladesh",
    "Comilla is a city in Bangladesh",
    "Paris is the capital of France",
    "Chittagong is a major port city in Bangladesh",
]

query = "Tell me about Comilla"

# Generate document embeddings
doc_embeddings = embedding.embed_documents(documents, task_type="RETRIEVAL_DOCUMENT")

# Generate query embedding
query_embedding = embedding.embed_query(query, task_type="RETRIEVAL_QUERY")

# Calculate similarity
scores = cosine_similarity(
    np.asarray([query_embedding], dtype=np.float32),
    np.asarray(doc_embeddings, dtype=np.float32),
)[0]

# Get the most relevant document
index = np.argmax(scores)

print("Query:", query)
print("Best matching document:", documents[index])
print("Similarity score:", scores[index])
