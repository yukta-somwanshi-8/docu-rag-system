import os
from dotenv import load_dotenv
from src.vectorstore import FaissVectorStore
from langchain_groq import ChatGroq
from src.data_loader import load_all_documents

load_dotenv()


class RAGSearch:

    def __init__(
        self,
        persist_dir: str = "faiss_store",
        embedding_model: str = "all-MiniLM-L6-v2",
        llm_model: str = "openai/gpt-oss-20b"
    ):

        self.vectorstore = FaissVectorStore(
            persist_dir, embedding_model
        )

        faiss_path = os.path.join(persist_dir, "faiss.index")
        meta_path = os.path.join(persist_dir, "metadata.pkl")

        # Build the vector store if saved files don't exist
        if not (os.path.exists(faiss_path) and os.path.exists(meta_path)):

            docs = load_all_documents("data")

            if not docs:
                raise ValueError("No documents found in data folder.")

            self.vectorstore.build_from_documents(docs)

        # Initialize Groq LLM
        groq_api_key = os.getenv("GROQ_API_KEY")

        if not groq_api_key:
            raise ValueError("GROQ_API_KEY not found in .env file.")

        self.llm = ChatGroq(
            groq_api_key=groq_api_key,
            model_name=llm_model,
            temperature=0.1
        )

        print(f"[INFO] Groq LLM initialized: {llm_model}")

    def search_and_summarize(
        self, query: str, top_k: int = 5
    ) -> str:

        results = self.vectorstore.query(
            query, top_k=top_k
        )

        texts = []

        for result in results:

            if isinstance(result, dict):
                metadata = result.get("metadata") or {}

                text = (
                    metadata.get("text")
                    or result.get("page_content")
                    or result.get("text")
                    or result.get("document")
                )

            else:
                text = getattr(result, "page_content", "")

            if text:
                texts.append(text)

        context = "\n\n".join(texts)

        if not context:
            return "No relevant documents found."

        prompt = f"""
        Answer the following query using the provided context.

        Query: {query}

        Context:
        {context}

        Provide a clear and concise answer.
        """

        response = self.llm.invoke(prompt)

        return response.content
