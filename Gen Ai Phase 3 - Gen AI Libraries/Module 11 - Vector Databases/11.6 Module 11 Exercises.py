import chromadb
import numpy as np
import time
import json
import re


# =====================================================
# INITIALIZE CHROMADB
# =====================================================

client = chromadb.PersistentClient(
    path="./module11_db"
)


# =====================================================
# EXERCISE 1 - VECTOR DB BENCHMARK
# =====================================================

class VectorDBBenchmark:

    def __init__(self):

        self.collection = client.get_or_create_collection(
            name="benchmark_collection"
        )

    def insert_documents(self, total=1000):

        print("\n[INFO] Inserting documents...")

        ids = [f"doc_{i}" for i in range(total)]

        documents = [
            f"This is mock document number {i}. "
            "It contains information about artificial intelligence "
            "and machine learning."
            for i in range(total)
        ]

        # Insert in batches
        for start in range(0, total, 500):

            self.collection.upsert(
                ids=ids[start:start + 500],
                documents=documents[start:start + 500]
            )

        print(f"[SUCCESS] {total} documents inserted!")

    def run_benchmark(self, total_queries=100):

        print("\n[INFO] Running benchmark queries...")

        latencies = []

        for i in range(total_queries):

            query = f"artificial intelligence document {i}"

            start = time.perf_counter()

            self.collection.query(
                query_texts=[query],
                n_results=5
            )

            end = time.perf_counter()

            latencies.append((end - start) * 1000)

        avg_latency = np.mean(latencies)

        p95_latency = np.percentile(
            latencies, 95
        )

        total_time = sum(latencies) / 1000

        throughput = total_queries / total_time

        print("\n========== BENCHMARK RESULTS ==========")

        print(f"Total Documents       : {self.collection.count()}")
        print(f"Total Queries         : {total_queries}")
        print(f"Average Query Latency : {avg_latency:.2f} ms")
        print(f"95th Percentile       : {p95_latency:.2f} ms")
        print(f"Throughput            : {throughput:.2f} queries/second")

        print("[SUCCESS] Benchmark completed!")


# =====================================================
# EXERCISE 2 - MULTI COLLECTION SEARCH
# =====================================================

class MultiCollectionSearch:

    def __init__(self):

        self.collections = {}

        names = [
            "technology",
            "artificial_intelligence",
            "programming"
        ]

        for name in names:

            self.collections[name] = (
                client.get_or_create_collection(name=name)
            )

    def add_sample_data(self):

        sample_data = {

            "technology": [
                "Artificial intelligence is changing technology.",
                "Cloud computing provides online services."
            ],

            "artificial_intelligence": [
                "Machine learning is a branch of artificial intelligence.",
                "Neural networks are inspired by the human brain."
            ],

            "programming": [
                "Python is widely used for AI development.",
                "Programming helps build software applications."
            ]

        }

        for name, documents in sample_data.items():

            ids = [
                f"{name}_{i}"
                for i in range(len(documents))
            ]

            self.collections[name].upsert(
                ids=ids,
                documents=documents
            )

        print("\n[SUCCESS] Sample collections created!")

    def search(self, query, top_k=5):

        print(f"\n[INFO] Searching: {query}")

        all_results = []

        for name, collection in self.collections.items():

            count = collection.count()

            if count == 0:
                continue

            results = collection.query(
                query_texts=[query],
                n_results=min(top_k, count)
            )

            for i, doc_id in enumerate(results["ids"][0]):

                distance = results["distances"][0][i]

                score = 1 / (1 + distance)

                all_results.append({

                    "id": doc_id,
                    "document": results["documents"][0][i],
                    "collection": name,
                    "score": score

                })

        all_results.sort(
            key=lambda x: x["score"],
            reverse=True
        )

        print("\n========== MERGED SEARCH RESULTS ==========")

        for rank, result in enumerate(all_results[:top_k], 1):

            print(f"\nRank       : {rank}")
            print(f"Document   : {result['document']}")
            print(f"Collection : {result['collection']}")
            print(f"Score      : {result['score']:.4f}")

        print("\n[SUCCESS] Multi-collection search completed!")


# =====================================================
# EXERCISE 3 - TENANT ISOLATED VECTOR STORE
# =====================================================

class TenantVectorStore:

    def __init__(self):

        self.client = client

    def get_collection(self, tenant_id):

        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", tenant_id):
            raise ValueError("Invalid tenant ID")

        collection_name = f"tenant_{tenant_id}"

        return self.client.get_or_create_collection(
            name=collection_name
        )

    def add(self, tenant_id, documents, ids):

        collection = self.get_collection(tenant_id)

        collection.upsert(
            ids=ids,
            documents=documents
        )

        print(
            f"[SUCCESS] {len(documents)} documents added "
            f"to tenant_{tenant_id}"
        )

    def search(self, tenant_id, query, top_k=5):

        collection = self.get_collection(tenant_id)

        if collection.count() == 0:

            print(f"No documents found for tenant_{tenant_id}")
            return

        results = collection.query(
            query_texts=[query],
            n_results=min(top_k, collection.count())
        )

        print(f"\nSearch results for tenant_{tenant_id}:")
        print(f"Query: {query}")

        for i, document in enumerate(
            results["documents"][0], 1
        ):

            print(f"{i}. {document}")


# =====================================================
# EXERCISE 4 - JSON EXPORT
# =====================================================

def export_collection():

    print("\n========== CHROMADB JSON EXPORT ==========")

    collection = client.get_collection(
        name="benchmark_collection"
    )

    data = collection.get(
        include=[
            "documents",
            "embeddings",
            "metadatas"
        ]
    )

    exported_data = []

    for i, doc_id in enumerate(data["ids"]):

        embedding = data["embeddings"][i]

        exported_data.append({

            "id": doc_id,

            "text": data["documents"][i],

            "embedding": (
                embedding.tolist()
                if embedding is not None
                else None
            ),

            "metadata": data["metadatas"][i]

        })

    with open(
        "chroma_backup.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            exported_data,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"[SUCCESS] Exported {len(exported_data)} documents!")
    print("[INFO] File: chroma_backup.json")


# =====================================================
# EXERCISE 4 - JSON IMPORT
# =====================================================

def import_collection():

    print("\n========== CHROMADB JSON IMPORT ==========")

    with open(
        "chroma_backup.json",
        "r",
        encoding="utf-8"
    ) as file:

        data = json.load(file)

    collection = client.get_or_create_collection(
        name="imported_collection"
    )

    if not data:

        print("[INFO] No documents to import.")
        return

    ids = [
        item["id"]
        for item in data
    ]

    documents = [
        item["text"]
        for item in data
    ]

    metadatas = []
    for item in data:
        metadata = item.get("metadata")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError(
                f"Metadata untuk dokumen {item.get('id')!r} harus berupa object atau null."
            )
        if isinstance(metadata, dict):
            metadata = {
                key: value
                for key, value in metadata.items()
                if value is not None
            }
        metadatas.append(metadata or None)

    upsert_kwargs = {
        "ids": ids,
        "documents": documents,
    }

    # Older backups may contain {}, which ChromaDB rejects as metadata.
    if any(metadata is not None for metadata in metadatas):
        upsert_kwargs["metadatas"] = metadatas

    # Restore original embeddings when available.
    if all(item.get("embedding") is not None for item in data):
        upsert_kwargs["embeddings"] = [
            item["embedding"]
            for item in data
        ]

    collection.upsert(**upsert_kwargs)

    print(f"[SUCCESS] Imported {len(data)} documents!")

    print(f"Target Collection: imported_collection")
    print(f"Total Documents  : {collection.count()}")


# =====================================================
# MAIN PROGRAM - RUN ALL EXERCISES
# =====================================================

if __name__ == "__main__":

    print("\n" + "=" * 55)
    print("          MODULE 11.6 - CHROMADB EXERCISES")
    print("=" * 55)

    # EXERCISE 1
    print("\n\nEXERCISE 1 - VECTOR DB BENCHMARK")

    benchmark = VectorDBBenchmark()

    benchmark.insert_documents(1000)

    benchmark.run_benchmark(100)

    # EXERCISE 2
    print("\n\nEXERCISE 2 - MULTI COLLECTION SEARCH")

    multi_search = MultiCollectionSearch()

    multi_search.add_sample_data()

    multi_search.search(
        "How does artificial intelligence work?",
        top_k=5
    )

    # EXERCISE 3
    print("\n\nEXERCISE 3 - TENANT ISOLATION")

    tenant_store = TenantVectorStore()

    tenant_store.add(
        "A",
        [
            "Introduction to Machine Learning",
            "Artificial Intelligence Fundamentals",
            "Deep Learning with Neural Networks"
        ],
        ["a1", "a2", "a3"]
    )

    tenant_store.add(
        "B",
        [
            "Business Data Analysis",
            "Financial Management System"
        ],
        ["b1", "b2"]
    )

    tenant_store.search(
        "A",
        "machine learning"
    )

    tenant_store.search(
        "B",
        "business data"
    )

    # EXERCISE 4
    print("\n\nEXERCISE 4 - JSON EXPORT & IMPORT")

    export_collection()

    import_collection()

    # FINISH
    print("\n" + "=" * 55)
    print("       ALL EXERCISES COMPLETED SUCCESSFULLY!")
    print("=" * 55)
