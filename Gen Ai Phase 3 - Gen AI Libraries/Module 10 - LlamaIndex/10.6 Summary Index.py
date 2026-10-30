from llama_index.core import SummaryIndex, Document, Settings
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

openrouter_api_key = os.getenv("OPENROUTER_API_KEY")

if not openrouter_api_key:
    raise RuntimeError(
        "OPENROUTER_API_KEY belum disetel di file .env."
    )

openrouter_model = os.getenv(
    "OPENROUTER_MODEL",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
)

# Configure OpenRouter LLM
Settings.llm = OpenAILike(
    model=openrouter_model,
    api_base="https://openrouter.ai/api/v1",
    api_key=openrouter_api_key,
    is_chat_model=True,
    context_window=32768,
)

# Configure Hugging Face embeddings
Settings.embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Simulate a long document split into multiple sections
sections = [
    Document(
        text="Introduction: This report analyses the performance of five LLMs on coding, reasoning, and language tasks."
    ),
    Document(
        text="Section 1 - Coding: Claude Sonnet 4.5 scored highest on HumanEval with 94.2%. GPT-4o followed at 90.1%."
    ),
    Document(
        text="Section 2 - Reasoning: GPT-4o led on GSM8K with 97.1%. Claude Sonnet 4.5 achieved 96.8%."
    ),
    Document(
        text="Section 3 - Language: Both models performed similarly on MMLU, within 1% of each other."
    ),
    Document(
        text="Conclusion: For coding tasks, prefer Claude Sonnet 4.5. For balanced performance, GPT-4o is the safer choice."
    ),
]

# Create Summary Index
index = SummaryIndex.from_documents(sections)

# Create query engine
query_engine = index.as_query_engine()

# Run query
if __name__ == "__main__":
    response = query_engine.query(
        "Which model should I use for a coding project?"
    )
    print(response)
