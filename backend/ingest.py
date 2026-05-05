import json
from collections import defaultdict

from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

ARTICLE_METADATA = {

    "19": {
        "category": "Fundamental Rights",
        "part": "Part III",
        "topics": [
            "speech",
            "expression",
            "assembly",
            "association",
            "movement",
            "profession",
            "freedom"
        ]
    },

    "21": {
        "category": "Fundamental Rights",
        "part": "Part III",
        "topics": [
            "life",
            "liberty",
            "privacy",
            "personal liberty"
        ]
    },

    "14": {
        "category": "Fundamental Rights",
        "part": "Part III",
        "topics": [
            "equality",
            "equal protection",
            "law"
        ]
    }

}

# Load dataset
with open("data/constitution.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Group clauses by article
articles = defaultdict(list)

for item in data:
    article_number = item.get("article", "Unknown")
    articles[article_number].append(item)

documents = []

# Create one document per article
for article_number, clauses in articles.items():

    title = clauses[0].get("title", "")

    combined_text = ""

    for clause in clauses:

        clause_no = clause.get("clause", "")
        clause_text = clause.get("text", "")

        combined_text += f"""
        {clause_no}
        {clause_text}
        """

    final_text = f"""
    Article: {article_number}

    Title:
    {title}

    Full Content:
    {combined_text}
    """

    extra_metadata = ARTICLE_METADATA.get(
    article_number,
    {}
    )

    metadata = {
       "article": article_number,
       "title": title,
       "type": "article",

    **extra_metadata
  }

    doc = Document(
        page_content=final_text,
        metadata=metadata
    )

    documents.append(doc)

print(f"Total article documents: {len(documents)}")

# Embedding model
embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

# Create vector DB
vectorstore = FAISS.from_documents(
    documents,
    embedding_model
)

# Save
vectorstore.save_local("vectorstore")

print("Improved vector database created successfully!")