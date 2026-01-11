# main.py
import os
from loader import load_car_manual
from splitter import split_text
from vectorstore import create_vectorstore
from rag_chain import build_rag_chain

# Ensure API Key exists
if "OPENAI_API_KEY" not in os.environ:
    raise ValueError("OPENAI_API_KEY environment variable not set")

# 1️⃣ Load the manual
documents = load_car_manual("mg-zs-warning-messages.html")

# 2️⃣ Split text
splits = split_text(documents)

# 3️⃣ Create vectorstore
retriever = create_vectorstore(splits)

# 4️⃣ Build RAG chain
rag = build_rag_chain(retriever)

# 5️⃣ Example query
query = "The Gasoline Particulate Filter Full warning has appeared. What does this mean and what should I do?"
answer = rag.invoke(query).content

print("\n===== Answer =====")
print(answer)
