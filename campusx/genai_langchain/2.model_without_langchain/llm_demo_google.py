import os

from google import genai

from dotenv import load_dotenv

load_dotenv()

client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

interaction = client.interactions.create(
    model="gemini-4-hydrogen", input="Explain how AI works in a few words"
)

print(interaction)
print(interaction.output_text)
