
import hashlib
import json
import os
from typing import List

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import (
    PydanticOutputParser,
    StrOutputParser
)
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ============================================================
# 1. PYDANTIC OUTPUT SCHEMAS
# ============================================================

class FactsOutput(BaseModel):
    facts: List[str] = Field(
        description="Exactly three key facts"
    )


class QuestionsOutput(BaseModel):
    questions: List[str] = Field(
        description="Exactly three quiz questions"
    )


class QueriesOutput(BaseModel):
    queries: List[str] = Field(
        description="Exactly three paraphrased queries"
    )


class GroundednessOutput(BaseModel):
    score: int = Field(
        description="Groundedness score from 0 to 10"
    )
    explanation: str = Field(
        description="Short explanation for the score"
    )


# ============================================================
# 2. LLM SETUP
# ============================================================

def create_llm():
    load_dotenv()

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY tidak ditemukan. "
            "Periksa file .env."
        )

    model_name = os.getenv(
        "OPENROUTER_MODEL",
        "nvidia/nemotron-3-ultra-550b-a55b:free"
    )

    llm = ChatOpenAI(
        model=model_name,
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        temperature=0,
        max_retries=2,
        timeout=120
    )

    return llm


# ============================================================
# EXERCISE 1: LCEL FACT EXTRACTION + QUIZ GENERATION
# ============================================================

def build_fact_quiz_chain(llm):

    facts_parser = PydanticOutputParser(
        pydantic_object=FactsOutput
    )

    questions_parser = PydanticOutputParser(
        pydantic_object=QuestionsOutput
    )

    fact_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Extract exactly three important facts from the "
            "supplied document. Only use information stated "
            "in the document.\n{format_instructions}"
        ),
        ("human", "Document:\n{document}")
    ]).partial(
        format_instructions=facts_parser.get_format_instructions()
    )

    fact_chain = fact_prompt | llm | facts_parser

    question_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Create exactly one clear quiz question for each "
            "supplied fact. Return exactly three questions "
            "and do not add answers.\n{format_instructions}"
        ),
        ("human", "Facts:\n{facts}")
    ]).partial(
        format_instructions=questions_parser.get_format_instructions()
    )

    question_chain = question_prompt | llm | questions_parser

    def run(document):

        extracted = fact_chain.invoke({
            "document": document
        })

        generated = question_chain.invoke({
            "facts": "\n".join(
                f"- {fact}" for fact in extracted.facts[:3]
            )
        })

        return {
            "facts": extracted.facts[:3],
            "questions": generated.questions[:3]
        }

    return run


# ============================================================
# EXERCISE 2: MANUAL MULTI-QUERY RETRIEVER
# ============================================================

def build_query_generator(llm):

    parser = PydanticOutputParser(
        pydantic_object=QueriesOutput
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Generate exactly three different paraphrases "
            "of the user's search query. Preserve the original "
            "meaning. Return three queries only.\n"
            "{format_instructions}"
        ),
        ("human", "Original query: {query}")
    ]).partial(
        format_instructions=parser.get_format_instructions()
    )

    return prompt | llm | parser


def multi_query_retrieve(query, retriever, llm):

    query_generator = build_query_generator(llm)

    generated = query_generator.invoke({
        "query": query
    })

    all_queries = [query] + generated.queries[:3]

    unique_documents = {}

    for search_query in all_queries:

        documents = retriever.invoke(search_query)

        for document in documents:

            content_hash = hashlib.sha256(
                document.page_content.encode("utf-8")
            ).hexdigest()

            if content_hash not in unique_documents:
                unique_documents[content_hash] = document

    return all_queries, list(unique_documents.values())


# ============================================================
# EXERCISE 3: MAP-REDUCE SUMMARIZATION
# ============================================================

def build_map_reduce_summarizer(
    llm,
    chunk_size=1800,
    chunk_overlap=150
):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    map_prompt = ChatPromptTemplate.from_template(
        "Summarize the following text chunk in 2-4 concise "
        "sentences. Preserve important facts and do not add "
        "information.\n\n"
        "TEXT CHUNK:\n{chunk}"
    )

    map_chain = map_prompt | llm | StrOutputParser()

    reduce_prompt = ChatPromptTemplate.from_template(
        "Combine the summaries below into one coherent "
        "final summary. Remove repetition, preserve key "
        "information, and do not add facts.\n\n"
        "CHUNK SUMMARIES:\n{summaries}"
    )

    reduce_chain = reduce_prompt | llm | StrOutputParser()

    def summarize(long_document):

        chunks = splitter.split_text(long_document)

        if not chunks:
            return {
                "total_chunks": 0,
                "chunk_summaries": [],
                "final_summary": ""
            }

        chunk_summaries = []

        for index, chunk in enumerate(chunks, start=1):

            print(
                f"Summarizing chunk {index}/{len(chunks)}..."
            )

            summary = map_chain.invoke({
                "chunk": chunk
            })

            chunk_summaries.append(summary)

        current_summaries = chunk_summaries

        while len(current_summaries) > 1:

            combined = "\n\n".join(
                f"Summary {i + 1}: {summary}"
                for i, summary in enumerate(current_summaries)
            )

            if len(combined) <= 10000:

                current_summaries = [
                    reduce_chain.invoke({
                        "summaries": combined
                    })
                ]

            else:

                batches = [
                    current_summaries[i:i + 5]
                    for i in range(0, len(current_summaries), 5)
                ]

                current_summaries = [
                    reduce_chain.invoke({
                        "summaries": "\n\n".join(batch)
                    })
                    for batch in batches
                ]

        return {
            "total_chunks": len(chunks),
            "chunk_summaries": chunk_summaries,
            "final_summary": current_summaries[0]
        }

    return summarize


# ============================================================
# EXERCISE 4: RAG ANSWER + GROUNDEDNESS QUALITY FILTER
# ============================================================

def build_rag_quality_chain(retriever, llm):

    answer_prompt = ChatPromptTemplate.from_template(
        "Answer the question using only the retrieved context. "
        "If the context does not contain the answer, say that "
        "the information is not available in the context.\n\n"
        "CONTEXT:\n{context}\n\n"
        "QUESTION:\n{question}"
    )

    answer_chain = answer_prompt | llm | StrOutputParser()

    score_parser = PydanticOutputParser(
        pydantic_object=GroundednessOutput
    )

    score_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Evaluate how well the answer is supported by "
            "the supplied context. Give an integer score "
            "from 0 to 10. A high score means the answer "
            "is fully supported by the context. "
            "Do not reward unsupported claims.\n"
            "{format_instructions}"
        ),
        (
            "human",
            "CONTEXT:\n{context}\n\nANSWER:\n{answer}"
        )
    ]).partial(
        format_instructions=score_parser.get_format_instructions()
    )

    score_chain = score_prompt | llm | score_parser

    def run(question):

        documents = retriever.invoke(question)

        context = "\n\n".join(
            doc.page_content for doc in documents
        )

        if not context.strip():
            context = "No relevant documents were retrieved."

        answer = answer_chain.invoke({
            "context": context,
            "question": question
        })

        evaluation = score_chain.invoke({
            "context": context,
            "answer": answer
        })

        return {
            "question": question,
            "answer": answer,
            "groundedness_score": max(
                0, min(10, evaluation.score)
            ),
            "explanation": evaluation.explanation,
            "retrieved_documents": documents
        }

    return run


# ============================================================
# DEMO DATA AND VECTOR STORE
# ============================================================

def create_vector_store():

    source_documents = [

        Document(
            page_content=(
                "Retrieval-Augmented Generation (RAG) is a "
                "technique that combines information retrieval "
                "with text generation. Before generating an "
                "answer, the system retrieves relevant documents "
                "and provides them to a language model as context."
            ),
            metadata={"source": "rag_intro"}
        ),

        Document(
            page_content=(
                "Embeddings convert text into numerical vectors. "
                "Texts with similar meanings are usually represented "
                "by vectors that are close to one another in the "
                "embedding space."
            ),
            metadata={"source": "embeddings"}
        ),

        Document(
            page_content=(
                "A vector database stores vector embeddings and "
                "supports similarity search. It can retrieve "
                "documents whose embeddings are semantically "
                "similar to a user's query."
            ),
            metadata={"source": "vector_database"}
        ),

        Document(
            page_content=(
                "RAG can help reduce unsupported answers by giving "
                "a language model relevant external context. "
                "The quality of the answer still depends on "
                "retrieval quality and how the model uses the "
                "retrieved information."
            ),
            metadata={"source": "rag_benefits"}
        )

    ]

    print("Loading HuggingFace embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vector_store = Chroma.from_documents(
        documents=source_documents,
        embedding=embeddings,
        collection_name="module09_exercise_99"
    )

    retriever = vector_store.as_retriever(
        search_kwargs={"k": 3}
    )

    return source_documents, retriever


# ============================================================
# MAIN EXECUTION
# ============================================================

def run_demo():

    llm = create_llm()

    source_documents, retriever = create_vector_store()

    # --------------------------------------------------------
    # EXERCISE 1
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("EXERCISE 1: LCEL FACT QUIZ")
    print("=" * 65)

    raw_document = "\n\n".join(
        document.page_content
        for document in source_documents
    )

    fact_quiz_chain = build_fact_quiz_chain(llm)

    result1 = fact_quiz_chain(raw_document)

    print("\nExtracted Facts:")

    for number, fact in enumerate(
        result1["facts"], start=1
    ):
        print(f"{number}. {fact}")

    print("\nGenerated Quiz Questions:")

    print(
        json.dumps(
            result1["questions"],
            indent=2,
            ensure_ascii=False
        )
    )

    # --------------------------------------------------------
    # EXERCISE 2
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("EXERCISE 2: MANUAL MULTI-QUERY RETRIEVER")
    print("=" * 65)

    original_query = (
        "How does RAG use embeddings to retrieve information?"
    )

    queries, retrieved_documents = multi_query_retrieve(
        original_query,
        retriever,
        llm
    )

    print("\nGenerated Queries:")

    for number, item in enumerate(queries, start=1):
        print(f"{number}. {item}")

    print(
        f"\nUnique Documents After Deduplication: "
        f"{len(retrieved_documents)}"
    )

    for number, document in enumerate(
        retrieved_documents, start=1
    ):
        print(f"\nDocument {number}:")
        print(document.page_content)

    # --------------------------------------------------------
    # EXERCISE 3
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("EXERCISE 3: MAP-REDUCE SUMMARIZATION")
    print("=" * 65)

    long_document = "\n\n".join(
        [document.page_content for document in source_documents] * 5
    )

    summarizer = build_map_reduce_summarizer(
        llm,
        chunk_size=1800,
        chunk_overlap=150
    )

    result3 = summarizer(long_document)

    print(
        f"\nOriginal Document Length: "
        f"{len(long_document)} characters"
    )

    print(f"Total Chunks: {result3['total_chunks']}")

    print("\nChunk Summaries:")

    for number, summary in enumerate(
        result3["chunk_summaries"], start=1
    ):
        print(f"\nChunk {number} Summary:")
        print(summary)

    print("\nFinal Summary:")
    print(result3["final_summary"])

    # --------------------------------------------------------
    # EXERCISE 4
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("EXERCISE 4: RAG RESPONSE QUALITY FILTER")
    print("=" * 65)

    rag_chain = build_rag_quality_chain(
        retriever,
        llm
    )

    result4 = rag_chain(
        "What is the purpose of RAG and how do embeddings help?"
    )

    print(f"\nQuestion: {result4['question']}")

    print("\nGenerated Answer:")
    print(result4["answer"])

    print(
        f"\nGroundedness Score: "
        f"{result4['groundedness_score']}/10"
    )

    print(f"Explanation: {result4['explanation']}")

    print(
        f"Retrieved Documents: "
        f"{len(result4['retrieved_documents'])}"
    )

    print("\nAll four exercises completed successfully!")


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:
        run_demo()

    except Exception as error:

        message = str(error)

        print("\nTerjadi kesalahan saat menjalankan program.")

        if "429" in message or "rate limit" in message.lower():

            print("OpenRouter menolak request karena rate limit/kuota.")
            print("Periksa kuota akun atau tunggu beberapa saat.")

        elif "401" in message or "unauthorized" in message.lower():

            print("API Key OpenRouter tidak valid.")
            print("Periksa kembali API Key pada file .env.")

        else:

            print(f"Detail Error: {message}")
