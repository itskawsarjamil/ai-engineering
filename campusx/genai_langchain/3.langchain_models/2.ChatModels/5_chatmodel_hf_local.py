from dotenv import load_dotenv

load_dotenv()
# os.environ["HF_HOME"] = "D:/code/ai_model_cache"
from huggingface_hub import constants
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

print(constants.HF_HUB_CACHE)

llm = HuggingFacePipeline.from_model_id(
    model_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    task="text-generation",
    device=-1,  # CPU
    pipeline_kwargs={"max_new_tokens": 100, "temperature": 0.7, "do_sample": True},
)

model = ChatHuggingFace(llm=llm)

result = model.invoke([("human", "write a poem on bd")])


if hasattr(result, "content"):
    print(result.content)
else:
    print(result)
