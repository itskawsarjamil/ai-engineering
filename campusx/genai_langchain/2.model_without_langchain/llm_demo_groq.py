import os

from dotenv import load_dotenv
from groq import Groq

load_dotenv()
client = Groq(
    api_key=os.getenv("GROQ_API_KEY"),
)

# Send request to Groq
result = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[{"role": "user", "content": "What is the capital of India?"}],
)

# Print response
print(result)
print(result.choices[0].message.content)
