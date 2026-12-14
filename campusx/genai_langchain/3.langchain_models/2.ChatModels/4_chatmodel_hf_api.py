import os

from dotenv import load_dotenv
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

load_dotenv()
print(os.getenv("HUGGINGFACEHUB_API_TOKEN") is not None)

llm = HuggingFaceEndpoint(
    model="deepseek-ai/DeepSeek-V4-Flash",
    task="text-generation",
    provider="auto",
    max_new_tokens=256,
    temperature=0.7,
)

model = ChatHuggingFace(llm=llm)

result = model.invoke([("human", "What is the capital of bd")])

if hasattr(result, "content"):
    print(result.content)
else:
    print(result)
