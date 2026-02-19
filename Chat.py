from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser

# Step 1: Use LLaMA via Ollama
llm = ChatOllama(
    model="llama3:8b",
    temperature=0.7
)

# Step 2: Prompt
prompt = ChatPromptTemplate.from_template(
    "You are a helpful assistant. Answer the user question: {question}"
)

# Step 3: Chain
chat_chain = prompt | llm | StrOutputParser()

# Step 4: Run
response = chat_chain.invoke({"question": "How to make rag pipeline from this?"})
print(response)
