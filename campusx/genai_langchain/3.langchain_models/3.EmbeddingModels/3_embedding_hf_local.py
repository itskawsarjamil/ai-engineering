from dotenv import load_dotenv

load_dotenv()

from langchain_huggingface import HuggingFaceEmbeddings
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

documents = [
    "Dhaka is the capital of Bangladesh",
    "Comilla is in the Chattogram Division",
    "Paris is the capital of France",
]

vector = embedding.embed_documents(documents)

print(str(vector))
query = "tell me about comilla"

doc_embeddings = embedding.embed_documents(documents)
query_embedding = embedding.embed_query(query)

scores = cosine_similarity(
    np.asarray([query_embedding], dtype=np.float32),
    np.asarray(doc_embeddings, dtype=np.float32),
)[0]

index, score = sorted(list(enumerate(scores)), key=lambda x: x[1])[-1]

print(query)
print(documents[index])
print("similarity score is:", score)
