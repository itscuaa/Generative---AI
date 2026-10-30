"""
Module 10 Exercises - LlamaIndex
1. Document Q&A from a folder of .txt files + source filenames
2. Compare VectorStoreIndex and SummaryIndex using 10 paragraphs and 5 questions
3. Metadata-filtered retrieval (year AND topic)
4. Two-stage retrieval: top-10 vector retrieval, then LLM re-ranking, return top-3

Install:
pip install llama-index-core llama-index-llms-openai-like llama-index-embeddings-huggingface sentence-transformers python-dotenv

.env:
OPENROUTER_API_KEY=your_openrouter_api_key
OPENROUTER_MODEL=nvidia/nemotron-3-ultra-550b-a55b:free

For Exercise 1, create a folder named "data_txt" beside this file and put .txt files in it.
"""

import os
import re
from pathlib import Path
from dotenv import load_dotenv

from llama_index.core import (
    Document,
    Settings,
    SimpleDirectoryReader,
    VectorStoreIndex,
    SummaryIndex,
)
from llama_index.core.schema import MetadataMode
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.vector_stores import (
    MetadataFilter,
    MetadataFilters,
    FilterCondition,
    FilterOperator,
)
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


# ============================================================
# SETUP LLM DAN EMBEDDING
# ============================================================

load_dotenv()

def setup_llm():
    api_key = os.getenv("OPENROUTER_API_KEY")
    model_name = os.getenv(
        "OPENROUTER_MODEL",
        "nvidia/nemotron-3-ultra-550b-a55b:free"
    )

    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY belum ditemukan. Isi API key di file .env."
        )

    return OpenAILike(
        model=model_name,
        api_base="https://openrouter.ai/api/v1",
        api_key=api_key,
        is_chat_model=True,
        is_function_calling_model=False,
        temperature=0,
        timeout=120,
        max_retries=2,
    )


def setup_settings():
    Settings.llm = setup_llm()

    # Embedding dijalankan secara lokal menggunakan HuggingFace.
    # Pertama kali dijalankan, model akan diunduh otomatis.
    Settings.embed_model = HuggingFaceEmbedding(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    Settings.chunk_size = 512
    Settings.chunk_overlap = 50


# ============================================================
# DATA 10 PARAGRAF UNTUK EXERCISE 2, 3, DAN 4
# ============================================================

PARAGRAPHS = [
    {
        "text": "Embedding adalah representasi data dalam bentuk vektor angka. "
                "Representasi ini membantu komputer memahami kemiripan makna "
                "antara teks yang berbeda.",
        "year": 2024,
        "topic": "embeddings",
    },
    {
        "text": "Dalam pemrosesan bahasa alami, embedding digunakan untuk "
                "mengubah kata, kalimat, atau dokumen menjadi vektor numerik "
                "agar dapat dibandingkan berdasarkan kemiripan.",
        "year": 2024,
        "topic": "embeddings",
    },
    {
        "text": "Cosine similarity merupakan metode untuk mengukur kemiripan "
                "arah antara dua vektor. Nilai yang lebih tinggi menunjukkan "
                "bahwa kedua vektor memiliki arah yang semakin mirip.",
        "year": 2024,
        "topic": "embeddings",
    },
    {
        "text": "Vector database menyimpan embedding dan memungkinkan sistem "
                "mencari dokumen berdasarkan kedekatan vektor, bukan hanya "
                "berdasarkan kecocokan kata secara langsung.",
        "year": 2024,
        "topic": "vector_database",
    },
    {
        "text": "Retrieval-Augmented Generation atau RAG menggabungkan proses "
                "pencarian informasi dengan model bahasa. Informasi yang "
                "ditemukan digunakan sebagai konteks untuk menyusun jawaban.",
        "year": 2024,
        "topic": "rag",
    },
    {
        "text": "Chunking adalah proses membagi dokumen panjang menjadi bagian "
                "yang lebih kecil. Pembagian ini membantu proses indexing dan "
                "retrieval agar informasi yang relevan lebih mudah ditemukan.",
        "year": 2023,
        "topic": "document_processing",
    },
    {
        "text": "Metadata merupakan informasi tambahan yang menjelaskan sebuah "
                "dokumen, misalnya tahun, kategori, penulis, atau topik. Metadata "
                "dapat digunakan untuk membatasi hasil pencarian.",
        "year": 2024,
        "topic": "metadata",
    },
    {
        "text": "LlamaIndex menyediakan komponen untuk menghubungkan data dengan "
                "model bahasa. Data dapat dimuat, diindeks, dicari, dan digunakan "
                "sebagai konteks untuk menjawab pertanyaan.",
        "year": 2024,
        "topic": "llamaindex",
    },
    {
        "text": "SummaryIndex menyusun informasi dokumen agar dapat digunakan "
                "untuk menjawab pertanyaan yang membutuhkan rangkuman atau "
                "pemahaman secara menyeluruh.",
        "year": 2023,
        "topic": "indexing",
    },
    {
        "text": "VectorStoreIndex membuat indeks berbasis embedding. Ketika "
                "pertanyaan diberikan, sistem mencari bagian dokumen yang "
                "memiliki kemiripan vektor dengan pertanyaan tersebut.",
        "year": 2024,
        "topic": "indexing",
    },
]


def make_documents():
    """Mengubah 10 paragraf menjadi dokumen LlamaIndex dengan metadata."""
    return [
        Document(
            text=item["text"],
            metadata={
                "paragraph_id": f"P{i + 1}",
                "year": item["year"],
                "topic": item["topic"],
            },
        )
        for i, item in enumerate(PARAGRAPHS)
    ]


# ============================================================
# EXERCISE 1
# Document Q&A dari folder .txt dan menampilkan nama sumber
# ============================================================

def build_txt_qa_system(folder_path="data_txt"):
    folder = Path(folder_path)

    if not folder.exists():
        raise FileNotFoundError(
            f"Folder '{folder}' belum ada. Buat folder tersebut dan masukkan file .txt."
        )

    documents = SimpleDirectoryReader(
        input_dir=str(folder),
        required_exts=[".txt"],
        filename_as_id=True,
    ).load_data()

    if not documents:
        raise ValueError(f"Tidak ada file .txt yang ditemukan di folder '{folder}'.")

    index = VectorStoreIndex.from_documents(documents)
    query_engine = index.as_query_engine(similarity_top_k=3)

    def ask(question: str) -> dict:
        response = query_engine.query(question)

        # Ambil nama file dari metadata node yang menjadi sumber jawaban.
        filenames = []
        for source_node in response.source_nodes:
            metadata = source_node.node.metadata
            filename = metadata.get("file_name") or metadata.get("file_path")

            if filename:
                filename = Path(filename).name
                if filename not in filenames:
                    filenames.append(filename)

        return {
            "answer": str(response),
            "source_filenames": filenames,
        }

    return ask


def run_exercise_1():
    print("\n========== EXERCISE 1 ==========")
    ask = build_txt_qa_system("data_txt")

    question = input("Masukkan pertanyaan: ")
    result = ask(question)

    print("\nJawaban:")
    print(result["answer"])
    print("\nNama file sumber:")
    for filename in result["source_filenames"]:
        print("-", filename)


# ============================================================
# EXERCISE 2
# Membandingkan VectorStoreIndex dan SummaryIndex
# menggunakan 10 paragraf dan 5 pertanyaan
# ============================================================

QUESTIONS = [
    "Apa yang dimaksud dengan embedding?",
    "Bagaimana cosine similarity digunakan?",
    "Apa fungsi metadata dalam pencarian dokumen?",
    "Jelaskan hubungan RAG dengan proses retrieval.",
    "Rangkum bagaimana embedding, vector database, dan LlamaIndex "
    "dapat digunakan dalam sistem pencarian dan tanya jawab dokumen.",
]


def run_exercise_2():
    print("\n========== EXERCISE 2 ==========")
    documents = make_documents()

    vector_index = VectorStoreIndex.from_documents(documents)
    summary_index = SummaryIndex.from_documents(documents)

    vector_query_engine = vector_index.as_query_engine(
        similarity_top_k=3,
        response_mode="compact",
    )
    summary_query_engine = summary_index.as_query_engine(
        response_mode="compact",
    )

    for number, question in enumerate(QUESTIONS, start=1):
        print(f"\n--- Pertanyaan {number} ---")
        print(question)

        vector_answer = vector_query_engine.query(question)
        summary_answer = summary_query_engine.query(question)

        print("\nJawaban VectorStoreIndex:")
        print(vector_answer)

        print("\nJawaban SummaryIndex:")
        print(summary_answer)

    print("\nCatatan perbandingan:")
    print(
        "- VectorStoreIndex biasanya lebih sesuai untuk mengambil fakta "
        "spesifik dari bagian dokumen yang paling relevan."
    )
    print(
        "- SummaryIndex biasanya lebih sesuai untuk pertanyaan yang membutuhkan "
        "rangkuman atau sintesis dari keseluruhan dokumen."
    )


# ============================================================
# EXERCISE 3
# Metadata-filtered retriever: year AND topic
# ============================================================

def ask_with_metadata_filter(question: str, query_metadata: dict):
    """
    query_metadata contoh:
    {"year": 2024, "topic": "embeddings"}

    Hasil retrieval hanya mengambil node yang memenuhi kedua filter.
    """
    required_keys = {"year", "topic"}
    if not required_keys.issubset(query_metadata):
        raise ValueError("query_metadata harus berisi 'year' dan 'topic'.")

    documents = make_documents()
    index = VectorStoreIndex.from_documents(documents)

    filters = MetadataFilters(
        filters=[
            MetadataFilter(
                key="year",
                value=query_metadata["year"],
                operator=FilterOperator.EQ,
            ),
            MetadataFilter(
                key="topic",
                value=query_metadata["topic"],
                operator=FilterOperator.EQ,
            ),
        ],
        condition=FilterCondition.AND,
    )

    retriever = VectorIndexRetriever(
        index=index,
        similarity_top_k=10,
        filters=filters,
    )

    query_engine = RetrieverQueryEngine.from_args(retriever)
    response = query_engine.query(question)

    matched_nodes = []
    for item in response.source_nodes:
        matched_nodes.append({
            "text": item.node.get_content(metadata_mode=MetadataMode.NONE),
            "metadata": item.node.metadata,
        })

    return {
        "answer": str(response),
        "filters": query_metadata,
        "matched_nodes": matched_nodes,
    }


def run_exercise_3():
    print("\n========== EXERCISE 3 ==========")

    # Contoh metadata yang diminta pada soal.
    query_metadata = {
        "year": 2024,
        "topic": "embeddings",
    }

    question = "Jelaskan pengertian dan kegunaan embedding."

    result = ask_with_metadata_filter(question, query_metadata)

    print("Metadata filter:", result["filters"])
    print("\nJawaban:")
    print(result["answer"])

    print("\nNode yang lolos filter:")
    for node in result["matched_nodes"]:
        print("\nMetadata:", node["metadata"])
        print("Isi:", node["text"])


# ============================================================
# EXERCISE 4
# Two-stage retrieval:
# 1. Ambil top-10 dari VectorIndexRetriever
# 2. Minta LLM memberi skor relevansi 0-10
# 3. Kembalikan hanya top-3
# ============================================================

def get_llm_score(question: str, node_text: str) -> int:
    prompt = f"""
Kamu bertugas menilai relevansi sebuah dokumen terhadap pertanyaan.

Pertanyaan:
{question}

Isi dokumen:
{node_text}

Berikan skor relevansi bilangan bulat dari 0 sampai 10.
0 berarti tidak relevan dan 10 berarti sangat relevan.

Balas HANYA dengan satu angka antara 0 dan 10.
"""
    result = Settings.llm.complete(prompt)
    match = re.search(r"\b(10|[0-9])\b", result.text.strip())

    if not match:
        return 0

    return int(match.group(1))


def retrieve_and_rerank(question: str, top_k: int = 10, final_k: int = 3):
    documents = make_documents()
    index = VectorStoreIndex.from_documents(documents)

    # Tahap 1: retrieval berdasarkan kemiripan embedding.
    retriever = VectorIndexRetriever(
        index=index,
        similarity_top_k=top_k,
    )
    retrieved_nodes = retriever.retrieve(question)

    # Tahap 2: LLM memberi skor relevansi untuk setiap node.
    reranked_results = []

    for item in retrieved_nodes:
        node_text = item.node.get_content(metadata_mode=MetadataMode.NONE)
        llm_score = get_llm_score(question, node_text)

        reranked_results.append({
            "score": llm_score,
            "text": node_text,
            "metadata": item.node.metadata,
            "vector_score": item.score,
        })

    # Urutkan dari skor LLM tertinggi, lalu ambil hanya 3 teratas.
    reranked_results.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return reranked_results[:final_k]


def run_exercise_4():
    print("\n========== EXERCISE 4 ==========")
    question = (
        "Bagaimana embedding membantu proses pencarian informasi "
        "pada VectorStoreIndex?"
    )

    results = retrieve_and_rerank(
        question=question,
        top_k=10,
        final_k=3,
    )

    print("Pertanyaan:", question)
    print("\nTop-3 hasil setelah LLM re-ranking:")

    for rank, item in enumerate(results, start=1):
        print(f"\nPeringkat {rank}")
        print("Skor LLM:", item["score"], "/ 10")
        print("Metadata:", item["metadata"])
        print("Isi dokumen:", item["text"])


# ============================================================
# MENU UTAMA
# ============================================================

if __name__ == "__main__":
    setup_settings()

    while True:
        print("\n================================")
        print("       MODULE 10 EXERCISES")
        print("================================")
        print("1. Document Q&A dari folder .txt")
        print("2. Perbandingan VectorStoreIndex dan SummaryIndex")
        print("3. Metadata-filtered Retriever")
        print("4. Two-stage Retrieval dan LLM Re-ranking")
        print("0. Keluar")

        choice = input("\nPilih latihan (0-4): ").strip()

        try:
            if choice == "1":
                run_exercise_1()
            elif choice == "2":
                run_exercise_2()
            elif choice == "3":
                run_exercise_3()
            elif choice == "4":
                run_exercise_4()
            elif choice == "0":
                print("Program selesai.")
                break
            else:
                print("Pilihan tidak valid. Masukkan angka 0 sampai 4.")
        except Exception as error:
            print(f"\nTerjadi error: {error}")
            print(
                "Periksa instalasi package, API key OpenRouter, "
                "dan isi folder data_txt."
            )
