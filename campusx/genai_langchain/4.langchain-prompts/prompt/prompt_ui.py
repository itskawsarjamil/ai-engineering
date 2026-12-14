import json
import warnings

import streamlit as st
from dotenv import load_dotenv
from langchain_core._api import LangChainBetaWarning
from langchain_core.load import load
from langchain_groq import ChatGroq

load_dotenv()
model = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

st.header("Reasearch Tool")

paper_input = st.selectbox(
    "Select Research Paper Name",
    [
        "Attention Is All You Need",
        "BERT: Pre-training of Deep Bidirectional Transformers",
        "GPT-3: Language Models are Few-Shot Learners",
        "Diffusion Models Beat GANs on Image Synthesis",
    ],
)

style_input = st.selectbox(
    "Select Explanation Style",
    ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"],
)

length_input = st.selectbox(
    "Select Explanation Length",
    [
        "Short (1-2 paragraphs)",
        "Medium (3-5 paragraphs)",
        "Long (detailed explanation)",
    ],
)

# Load the JSON data and reconstruct the LangChain object
with open("template.json", "r", encoding="utf-8") as f:
    template_dict = json.load(f)

warnings.filterwarnings("ignore", category=LangChainBetaWarning)

template = load(template_dict, allowed_objects="core")


if st.button("Summarize"):
    chain = template | model
    result = chain.invoke(
        {
            "paper_input": paper_input,
            "style_input": style_input,
            "length_input": length_input,
        }
    )
    st.write(result.content)
