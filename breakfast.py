import os

from dotenv import load_dotenv
load_dotenv()
apikey=os.getenv("OPENAI_API_KEY")

from langchain_openai import ChatOpenAI
llm = ChatOpenAI(model="gpt-4o-mini")


prompt = """Suggest exactly 5 healthy vegetarian breakfast ideas.

Each breakfast should include vegetables, protein,
or whole grains.

Format your response as:
1. Breakfast idea
2. Breakfast idea
3. Breakfast idea
4. Breakfast idea
5. Breakfast idea

Keep each idea on one line.
Do not include any introduction or explanation.
"""


reply = llm.invoke(prompt)
print(reply.content)
#print(reply) displays the complete message object.
#print(reply.content) displays the response content.