# splitter.py
from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_text(documents, chunk_size=800, chunk_overlap=150):
    """
    Split documents into chunks for better semantic retrieval.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]
    )
    splits = text_splitter.split_documents(documents)
    return splits
