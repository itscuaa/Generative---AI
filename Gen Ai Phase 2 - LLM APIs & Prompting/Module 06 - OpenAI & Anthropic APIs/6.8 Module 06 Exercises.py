import os
import time
import asyncio
import httpx
import pandas as pd
import openai
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


# ==========================================
# EXERCISE 1: Rate Limit & Retry Logic
# ==========================================
def retry_on_rate_limit(client, messages, max_retries=5, system="", max_tokens=512):
    """
    Retry an API call when RateLimitError occurs using OpenRouter/OpenAI.
    """
    api_messages = []
    if system:
        api_messages.append({"role": "system", "content": system})
    api_messages += messages

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model="openrouter/free",
                max_tokens=max_tokens,
                messages=api_messages,
            )
            return response

        except openai.RateLimitError:
            if attempt == max_retries - 1:
                raise

            wait_time = 2 ** attempt
            print(f"Rate limit reached. Retrying in {wait_time} seconds...")
            time.sleep(wait_time)

    raise RuntimeError("Maximum retries exceeded.")


class MockRateLimitClient:
    def __init__(self, failures_before_success=3):
        self.failures_before_success = failures_before_success
        self.attempts = 0

    class Chat:
        def __init__(self, parent):
            self.parent = parent
            self.completions = self.Completions(parent)

        class Completions:
            def __init__(self, parent):
                self.parent = parent

            def create(self, **kwargs):
                self.parent.attempts += 1
                if self.parent.attempts <= self.parent.failures_before_success:
                    err_response = httpx.Response(429, request=httpx.Request("POST", "http://test"))
                    raise openai.RateLimitError(message="Mock rate limit", response=err_response, body=None)

                return MockResponse()

    @property
    def chat(self):
        return self.Chat(self)


class MockResponse:
    class Choice:
        class Message:
            content = "Mock response after retry."
        message = Message()
    choices = [Choice()]
    
    class Usage:
        prompt_tokens = 10
        completion_tokens = 20
    usage = Usage()


# ==========================================
# EXERCISE 2: Token Budget Manager
# ==========================================
class BudgetExceeded(Exception):
    pass


class TokenBudgetManager:
    def __init__(self, max_tokens: int):
        self.max_tokens = max_tokens
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    @property
    def total_tokens(self):
        return self.total_input_tokens + self.total_output_tokens

    def add_usage(self, input_tokens: int, output_tokens: int):
        new_total = self.total_tokens + input_tokens + output_tokens
        if new_total > self.max_tokens:
            raise BudgetExceeded(f"Budget exceeded. Limit: {self.max_tokens}, requested: {new_total}")

        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens

    def remaining_tokens(self):
        return self.max_tokens - self.total_tokens


# ==========================================
# EXERCISE 3: Async Model Comparison
# ==========================================
async def call_model(client, model: str, prompt: str):
    start_time = time.perf_counter()
    try:
        response = await asyncio.to_thread(
            client.chat.completions.create,
            model=model,
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}]
        )
        latency_ms = (time.perf_counter() - start_time) * 1000
        return {
            "model": model,
            "response_text": response.choices[0].message.content[:50] + "..." if response.choices[0].message.content else "Empty response",
            "input_tokens": response.usage.prompt_tokens if response.usage else 0,
            "output_tokens": response.usage.completion_tokens if response.usage else 0,
            "latency_ms": round(latency_ms, 2)
        }
    except Exception as error:
        latency_ms = (time.perf_counter() - start_time) * 1000
        return {
            "model": model,
            "response_text": f"ERROR: {error}",
            "input_tokens": 0,
            "output_tokens": 0,
            "latency_ms": round(latency_ms, 2)
        }


async def compare_models_async(client, prompt: str, models: list[str]) -> pd.DataFrame:
    tasks = [call_model(client, model, prompt) for model in models]
    results = await asyncio.gather(*tasks)
    return pd.DataFrame(results)


def compare_models(prompt: str, models: list[str]) -> pd.DataFrame:
    client = OpenAI(
        api_key=os.environ.get("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1"
    )
    return asyncio.run(compare_models_async(client, prompt, models))


# ==========================================
# EXERCISE 4: Streaming to File (Fixed)
# ==========================================
def stream_to_file(prompt: str, output_path: str, model_name: str = "openrouter/free"):
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("[ERROR] OPENROUTER_API_KEY tidak ditemukan di environment variable / file .env")
        return

    client = OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1"
    )

    print(f"Writing response to file '{output_path}' in real-time using model '{model_name}'...\n")
    
    written_bytes = 0
    try:
        response = client.chat.completions.create(
            model=model_name,
            max_tokens=512,
            stream=True,
            messages=[{"role": "user", "content": prompt}]
        )

        with open(output_path, "w", encoding="utf-8") as file:
            for chunk in response:
                if chunk.choices and len(chunk.choices) > 0:
                    delta = chunk.choices[0].delta
                    if hasattr(delta, "content") and delta.content:
                        text = delta.content
                        file.write(text)
                        file.flush()  # Paksa tulis ke disk secara langsung
                        os.fsync(file.fileno())  # Memastikan buffer OS benar-benar tertulis ke file
                        print(text, end="", flush=True)
                        written_bytes += len(text)

        if written_bytes == 0:
            print("\n\n[WARNING] Tidak ada teks yang diterima dari model API (File kosong).")
            print("Saran: Coba ganti nama model di OpenRouter, contoh: 'google/gemma-2-9b-it:free'")
        else:
            print(f"\n\n[SUCCESS] Response saved to: {output_path} ({written_bytes} karakter)")

    except Exception as e:
        print(f"\n[ERROR] Gagal melakukan streaming: {e}")


# ==========================================
# MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    print("=== EXERCISE 1 ===")
    print("Testing API simulation with Rate Limit error...")
    mock_client = MockRateLimitClient(failures_before_success=3)
    response = retry_on_rate_limit(mock_client, messages=[{"role": "user", "content": "Hello"}])
    print("Exercise 1 result:")
    print(response.choices[0].message.content)
    print("-" * 50)

    print("\n=== EXERCISE 2 ===")
    budget = TokenBudgetManager(max_tokens=1000)
    print("Initial total budget: 1000")
    print("Using 200 input, 150 output...")
    budget.add_usage(200, 150)
    print(f"Remaining tokens: {budget.remaining_tokens()}")
    
    print("Using 300 input, 200 output...")
    budget.add_usage(300, 200)
    print(f"Remaining tokens: {budget.remaining_tokens()}")
    
    print("Attempting to use tokens exceeding budget (add 200 in, 100 out)...")
    try:
        budget.add_usage(200, 100)
    except BudgetExceeded as e:
        print(f"Error successfully caught: {e}")
    print("-" * 50)

    # Menjalankan Exercise 3 & 4 jika API Key tersedia
    if os.environ.get("OPENROUTER_API_KEY"):
        print("\n=== EXERCISE 3 ===")
        print("Comparing model performance asynchronously...")
        models = ["openrouter/free"] 
        results = compare_models("Explain what a vector database is.", models)
        print("Exercise 3 result:")
        print(results.to_string(index=False))
        print("-" * 50)

        print("\n=== EXERCISE 4 ===")
        stream_to_file("Explain retrieval-augmented generation.", "exercise_4_output.txt", model_name="openrouter/free")
        print("-" * 50)
    else:
        print("\n[INFO] Exercise 3 & 4 dilewati karena OPENROUTER_API_KEY belum diset di file .env")