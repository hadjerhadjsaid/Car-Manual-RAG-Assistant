from langchain_community.document_loaders import UnstructuredHTMLLoader

def load_car_manual(file_path: str):
    loader = UnstructuredHTMLLoader(file_path=file_path)
    return loader.load()
