import os
from dotenv import load_dotenv

from qdrant_client import QdrantClient
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import SentenceTransformer, util
from PIL import Image
from io import BytesIO
import base64
from IPython.display import display, HTML

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not QDRANT_URL or not QDRANT_API_KEY:
    raise ValueError("Missing QDRANT_URL or QDRANT_API_KEY in .env")

if not GOOGLE_API_KEY:
    raise ValueError("Missing GOOGLE_API_KEY in .env")

def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=r"C:\ai_tutor\rag_app\models\all-MiniLM-L6-v2"
    )

embedding = get_embeddings()

client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
)

docsearch = QdrantVectorStore.from_existing_collection(
    embedding=embedding,
    collection_name="ragg",
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.4,
    google_api_key=GOOGLE_API_KEY,
)

system_prompt = """
You are a teaching assistant.

Use only the provided context to answer.
If not found, say you don't know.

Max 3 sentences.
Be clear and concise.

Context:
{context}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}")
])

question_answer_chain = create_stuff_documents_chain(llm, prompt)

def rag_chain_backend(query):
    docs = docsearch.similarity_search(query, k=2)

    images = []
    tables = []

    for doc in docs:
        for el in doc.metadata.get("orig_elements", []):
            if el.get("type") == "Image" and el.get("image_base64"):
                images.append(el["image_base64"])

            if el.get("type") == "Table" and el.get("html"):
                tables.append(el["html"])

    clean_docs = [
        Document(page_content=doc.page_content, metadata={})
        for doc in docs
    ]

    answer = question_answer_chain.invoke({
        "input": query,
        "context": clean_docs
    })

    return {
        "answer": answer,
        "images": images,
        "tables": tables,
        "docs":docs
    }

# Load once globally
model = SentenceTransformer('all-MiniLM-L6-v2')


def retrieve_relevant_visuals(
    docs,
    llm_output,
    threshold=0.45
):

    print("\n🔍 Retrieving Relevant Images & Tables...\n")

    answer_embedding = model.encode(
        llm_output,
        convert_to_tensor=True
    )

    relevant_images = []
    relevant_tables = []

    seen_captions = set()
    seen_tables = set()

    for doc in docs:

        orig_elements = doc.metadata.get("orig_elements", [])

        for el in orig_elements:

            # =========================
            # IMAGE PROCESSING
            # =========================
            if el.get("type") == "Image":

                caption = (
                    el.get("caption")
                    or el.get("description")
                    or ""
                ).strip()

                image_base64 = el.get("image_base64")

                if not caption or not image_base64:
                    continue

                if caption in seen_captions:
                    continue

                seen_captions.add(caption)

                caption_embedding = model.encode(
                    caption,
                    convert_to_tensor=True
                )

                score = util.cos_sim(
                    answer_embedding,
                    caption_embedding
                ).item()

                if score >= threshold:

                    relevant_images.append({
                        "caption": caption,
                        "score": score,
                        "image_base64": image_base64
                    })

            # =========================
            # TABLE PROCESSING
            # =========================
            elif el.get("type") == "Table":

                table_html = el.get("html", "")
                table_text = (
                    el.get("text")
                    or el.get("table_text")
                    or ""
                ).strip()

                if not table_html or not table_text:
                    continue

                if table_text in seen_tables:
                    continue

                seen_tables.add(table_text)

                table_embedding = model.encode(
                    table_text,
                    convert_to_tensor=True
                )

                score = util.cos_sim(
                    answer_embedding,
                    table_embedding
                ).item()

                if score >= threshold:

                    relevant_tables.append({
                        "html": table_html,
                        "score": score
                    })

    # =========================
    # SORT RESULTS
    # =========================
    relevant_images = sorted(
        relevant_images,
        key=lambda x: x["score"],
        reverse=True
    )

    relevant_tables = sorted(
        relevant_tables,
        key=lambda x: x["score"],
        reverse=True
    )

    # =========================
    # DISPLAY IMAGES
    # =========================
    print("\n🖼️ Relevant Images:\n")

    for idx, item in enumerate(relevant_images):

        print(f"Image {idx+1}")
        print(f"Caption: {item['caption']}")
        print(f"Similarity: {item['score']:.2f}")

        try:
            image_bytes = base64.b64decode(
                item["image_base64"]
            )

            img = Image.open(BytesIO(image_bytes))
            display(img)

        except Exception as e:
            print("❌ Image display failed:", e)

        print("-" * 60)

    # =========================
    # DISPLAY TABLES
    # =========================
    print("\n📊 Relevant Tables:\n")

    for idx, table in enumerate(relevant_tables):

        print(f"Table {idx+1}")
        print(f"Similarity: {table['score']:.2f}")

        try:
            display(HTML(table["html"]))

        except Exception as e:
            print("❌ Table display failed:", e)

        print("-" * 60)

    print(f"\n✅ Images Found: {len(relevant_images)}")
    print(f"✅ Tables Found: {len(relevant_tables)}")

    return {
        "images": relevant_images,
        "tables": relevant_tables
    }

if __name__ == "__main__":
    query = "What is echo?"
    result = rag_chain_backend(query)

    visuals = retrieve_relevant_visuals(result["docs"],result["answer"])

    print("\n✅ ANSWER:\n")
    print(result["answer"])

    print("\n🖼️ IMAGES:", len(result["images"]))
    print("📊 TABLES:", len(result["tables"]))
