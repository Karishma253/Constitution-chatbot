from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# Load embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

# Load FAISS vector database
vectorstore = FAISS.load_local(
    "vectorstore",
    embedding_model,
    allow_dangerous_deserialization=True
)

# Create retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 2}
)

# Test query
query = "What is freedom of speech?"

results = retriever.invoke(query)

print("\nSEARCH RESULTS:\n")

for i, doc in enumerate(results, 1):

    print(f"RESULT {i}")
    print("-" * 50)

    print("METADATA:")
    print(doc.metadata)

    print("\nCONTENT:")
    print(doc.page_content)

    print("\n" + "=" * 80 + "\n")