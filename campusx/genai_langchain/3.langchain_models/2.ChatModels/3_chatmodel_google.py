from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# Initialize Gemini
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0)

# Invoke the model
result = llm.invoke("What is the capital of India?")

print(result.content)


print(result.content)
