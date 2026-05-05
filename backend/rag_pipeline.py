from ollama import chat

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from prompts import SYSTEM_PROMPT

# Embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

# Load vector database
vectorstore = FAISS.load_local(
    "vectorstore",
    embedding_model,
    allow_dangerous_deserialization=True
)

# Retriever
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 4}
)

# Chat loop
while True:

    query = input("\nAsk Question: ")
    if query.lower() == "exit":
        break

    constitutional_keywords = [
        "constitution",
        "article",
        "fundamental rights",
        "rights",
        "parliament",
        "president",
        "speech",
        "liberty",
        "equality",
        "citizen",
        "judiciary",
        "law",
        "amendment",
        "supreme court"
    ]

    if not any(
        keyword in query.lower()
        for keyword in constitutional_keywords
    ):

        print("\nANSWER:\n")

        print(
            "This question does not appear to be related "
            "to the Indian Constitution."
        )

        print("\n" + "=" * 80)

        continue

    # Retrieve relevant docs
    results_with_scores = vectorstore.similarity_search_with_score(
    query,
    k=4
   )
    filtered_results = []

    for doc, score in results_with_scores:
        print(score)

      # Lower score = more relevant
        if score < 0.5:
           filtered_results.append(doc)

    results = filtered_results

    if not results:

       print("\nANSWER:\n")
       print(
          "This question does not appear to be related "
          "to the Indian Constitution."
      )

       print("\n" + "=" * 80)

       continue

    query_lower = query.lower()

    results = sorted(
        results,
        key=lambda doc: any(
            topic in query_lower
            for topic in doc.metadata.get("topics", [])
       ),
       reverse=True
   )
    print("\nRETRIEVED ARTICLES:\n")

    for doc in results:
       print(
          f"Article {doc.metadata.get('article')} | "
          f"Topics: {doc.metadata.get('topics')}"
       )

    # Build context
    context = "\n\n".join([
        doc.page_content[:2000] for doc in results
    ])

    # Final prompt
    final_prompt = f"""
    {SYSTEM_PROMPT}

    Constitutional Context:
    {context}

    User Question:
    {query}
    """

    # Local LLM response
    response = chat(
        model="llama3:8b",
        messages=[
            {
                "role": "user",
                "content": final_prompt
            }
        ]
    )

    print("\nANSWER:\n")
    print(response["message"]["content"])

    print("\nSOURCES:\n")

    for doc in results:
        print(
            f"Article {doc.metadata.get('article')} - "
            f"{doc.metadata.get('title')}"
    )

    print("\n" + "=" * 80)