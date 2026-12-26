
from src.data_loader import load_all_documents
from src.vectorstore import FaissVectorStore
from src.search import RAGSearch


if __name__ == "__main__":

    # Load documents
    docs = load_all_documents("data")

    print(f"[INFO] Total documents loaded: {len(docs)}")

    # Initialize vector store
    store = FaissVectorStore()

    # Build and save vector store
    store.build_from_documents(docs)

    print("[INFO] Application setup completed!")