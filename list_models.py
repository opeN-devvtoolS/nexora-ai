import os
from dotenv import load_dotenv
from openai import OpenAI
from tools import rag_config

load_dotenv()
client = OpenAI(
    api_key=os.getenv(rag_config.GROQ_API_KEY_ENV),
    base_url=rag_config.GROQ_BASE_URL,
)

for model in client.models.list().data:   
    print(model.id)
