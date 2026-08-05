# views.py
import os
import base64
from dotenv import load_dotenv

from django.shortcuts import render

from qdrant_client import QdrantClient
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_qdrant import QdrantVectorStore
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_huggingface import HuggingFaceEmbeddings

from sentence_transformers import SentenceTransformer, util


# ============================================
# LOAD ENV
# ============================================

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")


# ============================================
# EMBEDDINGS
# ============================================

embedding = HuggingFaceEmbeddings(
    model_name=r"C:\ai_tutor\rag_app\models\all-MiniLM-L6-v2"
)

similarity_model = SentenceTransformer(
    'all-MiniLM-L6-v2'
)


# ============================================
# QDRANT
# ============================================

client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
)

docsearch = QdrantVectorStore(
    client=client,
    collection_name="ragg",
    embedding=embedding,
)


# ============================================
# GEMINI
# ============================================

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.4,
    google_api_key=GOOGLE_API_KEY,
)


# ============================================
# PROMPT
# ============================================

system_prompt = """
You are a teaching assistant.

Use only the provided context to answer.
If not found, say you don't know.

Keep answers concise and clear.
if query is general answer it.

Context:
{context}
"""

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}")
])

question_answer_chain = create_stuff_documents_chain(
    llm,
    prompt
)


# ============================================
# MAIN RAG
# ============================================

def rag_chain_backend(query):

    docs = docsearch.similarity_search(query, k=2)

    clean_docs = [
        Document(
            page_content=doc.page_content,
            metadata={}
        )
        for doc in docs
    ]

    answer = question_answer_chain.invoke({
        "input": query,
        "context": clean_docs
    })

    return {
        "answer": str(answer),
        "docs": docs
        }


# ============================================
# RETRIEVE RELEVANT IMAGES + TABLES
# ============================================


def retrieve_relevant_visuals(
    docs,
    llm_output,
    threshold=0.20
):

    print("\n🔍 Retrieving Relevant Images & Tables...\n")

    answer_embedding = similarity_model.encode(
        llm_output,
        convert_to_tensor=True
    )

    relevant_images = []
    relevant_tables = []

    seen_captions = set()
    seen_tables = set()

    total_tables_detected = 0

    for doc in docs:

        orig_elements = doc.metadata.get(
            "orig_elements",
            []
        )

        print(f"\n📄 Elements Found: {len(orig_elements)}")

        for el in orig_elements:

            # ===================================
            # IMAGE PROCESSING
            # ===================================

            if el.get("type") == "Image":

                print("\n🖼️ IMAGE DETECTED")

                caption = (
                    el.get("caption")
                    or el.get("description")
                    or ""
                ).strip()

                image_base64 = el.get("image_base64")

                if not caption or not image_base64:

                    print("❌ Image skipped")
                    continue

                if caption in seen_captions:

                    print("❌ Duplicate image skipped")
                    continue

                seen_captions.add(caption)

                print("📌 Caption:")
                print(caption[:200])

                caption_embedding = similarity_model.encode(
                    caption,
                    convert_to_tensor=True
                )

                score = util.cos_sim(
                    answer_embedding,
                    caption_embedding
                ).item()

                print(f"📊 Image Similarity Score: {score:.2f}")

                if score >= threshold:

                    print("✅ Image Added")

                    relevant_images.append({
                        "caption": caption,
                        "score": round(score, 2),
                        "image_base64": image_base64
                    })

                else:

                    print("❌ Image Rejected")

            # ===================================
            # TABLE PROCESSING
            # ===================================

            elif el.get("type") == "Table":

                total_tables_detected += 1

                print("\n📊 TABLE DETECTED")

                table_html = el.get("html", "")

                table_text = (
                    el.get("text")
                    or el.get("table_text")
                    or table_html
                ).strip()

                if not table_html:

                    print("❌ No HTML found in table")
                    continue

                if table_text in seen_tables:

                    print("❌ Duplicate table skipped")
                    continue

                seen_tables.add(table_text)

                print("\n📄 TABLE TEXT PREVIEW:")
                print(table_text[:300])

                print("\n📊 FULL TABLE CONTENT:")
                print(table_text)

                print("\n📊 TABLE HTML:")
                print(table_html[:500])

                table_embedding = similarity_model.encode(
                    table_text,
                    convert_to_tensor=True
                )

                score = util.cos_sim(
                    answer_embedding,
                    table_embedding
                ).item()

                print(f"\n📊 Table Similarity Score: {score:.2f}")

                if score >= threshold:

                    print("✅ Table Added")

                    relevant_tables.append({
                        "html": table_html,
                        "score": round(score, 2)
                    })

                else:

                    print("❌ Table Rejected")

                print("-" * 80)

    # ===================================
    # SORT RESULTS
    # ===================================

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

    # ===================================
    # FINAL DEBUG OUTPUT
    # ===================================

    print("\n===================================")
    print(f"🖼️ Total Images Retrieved: {len(relevant_images)}")
    print(f"📊 Total Tables Detected: {total_tables_detected}")
    print(f"✅ Total Tables Added: {len(relevant_tables)}")
    print("===================================\n")

    print("\n📊 RELEVANT TABLES ADDED:\n")

    for idx, table in enumerate(relevant_tables):

        print(f"Table {idx+1}")
        print(f"Similarity Score: {table['score']}")
        print("-" * 80)

    return {
        "images": relevant_images,
        "tables": relevant_tables
    }


    # ===================================
    # SORT RESULTS
    # ===================================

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

    # ===================================
    # FINAL DEBUG OUTPUT
    # ===================================

    print("\n===================================")
    print(f"🖼️ Total Images Retrieved: {len(relevant_images)}")
    print(f"📊 Total Tables Detected: {total_tables_detected}")
    print(f"✅ Total Tables Added: {len(relevant_tables)}")
    print("===================================\n")
    

    return {
        "images": relevant_images,
        "tables": relevant_tables
    }




# ============================================
# DJANGO VIEW
# ============================================
def home(request):

    return render(
        request,
        "chatbot/home.html"
    )



def chatbot(request):

    response = None
    query = None

    if request.method == "POST":

        query = request.POST.get("query")

        result = rag_chain_backend(query)

        visuals = retrieve_relevant_visuals(
            result["docs"],
            result["answer"]
        )

        response = {
            "answer": result["answer"],
            "images": visuals["images"],
            "tables": visuals["tables"]
        }
        

    return render(
        request,
        "chatbot/chat.html",
        {
            "response": response,
            "query": query
        }
    )