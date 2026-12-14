import json
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq

load_dotenv()
model = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

# Define dynamic prompt
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful AI assistant."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{user_input}"),
    ]
)
# Create chain
chain = prompt | model

# Chat history storage
history_file = Path("chat_history.json")

chat_history: list[BaseMessage] = []

# Load previous conversation
if history_file.exists():
    with history_file.open("r", encoding="utf-8") as f:
        saved_history = json.load(f)

    for message in saved_history:
        if message["role"] == "human":
            chat_history.append(HumanMessage(content=message["content"]))
        elif message["role"] == "ai":
            chat_history.append(AIMessage(content=message["content"]))


while True:
    user_input = input("You: ")
    if user_input.lower() == "exit":
        break

    result = chain.invoke({"chat_history": chat_history, "user_input": user_input})
    # # Generate dynamic prompt
    # formatted_prompt = prompt.invoke(
    #     {"chat_history": chat_history, "user_input": user_input}
    # )

    # # Get response
    # result = model.invoke(formatted_prompt)

    # Update chat history
    chat_history.append(HumanMessage(content=user_input))
    chat_history.append(AIMessage(content=result.content))

    print("AI:", result.content)

    saved_history = [
        {
            "role": "human" if isinstance(message, HumanMessage) else "ai",
            "content": message.content,
        }
        for message in chat_history
    ]

    with history_file.open("w", encoding="utf-8") as f:
        json.dump(saved_history, f, indent=4, ensure_ascii=False)

print("\nConversation saved successfully!")
