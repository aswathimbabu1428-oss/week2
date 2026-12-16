import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
load_dotenv()
apikey=os.getenv("OPENAI_API_KEY")
llm = ChatOpenAI(model="gpt-4o-mini")
prompts = [
    "What is Artificial Intelligence?",
    "Explain machine learning in simple words.",
    "Write a detailed 300-word explanation of Generative AI."
]
for p in prompts:
 print(llm.invoke(p).content)

 