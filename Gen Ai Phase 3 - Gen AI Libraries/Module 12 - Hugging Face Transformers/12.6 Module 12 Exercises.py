import gc
import random
import re
import time
from collections import defaultdict

import torch
from transformers import AutoTokenizer, pipeline, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType


# ============================================================
# GENERAL SETTINGS
# ============================================================

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = 0 if torch.cuda.is_available() else -1
TORCH_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 72)
print("MODULE 12 EXERCISES - REVISED")
print("PyTorch device:", TORCH_DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
print("=" * 72)


# ============================================================
# EXERCISE 1 - MODEL BENCHMARK
# ============================================================

class ModelBenchmark:
    def __init__(self, model_names, prompts):
        if len(model_names) != 2:
            raise ValueError("Exactly two model names are required.")
        if len(prompts) != 10:
            raise ValueError("Exactly 10 prompts are required.")

        self.model_names = model_names
        self.prompts = prompts
        self.generators = []

    def load_models(self):
        print("\nLoading models for Exercise 1...")
        for name in self.model_names:
            print("Loading:", name)
            generator = pipeline(
                "text-generation",
                model=name,
                tokenizer=name,
                device=DEVICE,
            )
            generator.tokenizer.pad_token = generator.tokenizer.eos_token
            self.generators.append(generator)

    def run(self):
        self.load_models()
        results = []

        for prompt_index, prompt in enumerate(self.prompts, start=1):
            row = {"prompt": prompt_index}

            for name, generator in zip(self.model_names, self.generators):
                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                start_time = time.perf_counter()
                generated = generator(
                    prompt,
                    max_new_tokens=30,
                    do_sample=False,
                    pad_token_id=generator.tokenizer.eos_token_id,
                    truncation=True,
                )[0]["generated_text"]

                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                latency = time.perf_counter() - start_time
                new_text = generated[len(prompt):].strip()
                output_length = len(new_text.split())

                row[name] = {
                    "latency": latency,
                    "output_length": output_length,
                }

            results.append(row)

        self.print_results(results)
        return results

    def print_results(self, results):
        model_a, model_b = self.model_names

        print("\nEXERCISE 1: MODEL BENCHMARK RESULTS")
        print("-" * 92)
        print(
            f"{'Prompt':<9}"
            f"{model_a + ' latency':<20}"
            f"{model_a + ' words':<15}"
            f"{model_b + ' latency':<22}"
            f"{model_b + ' words':<15}"
        )
        print("-" * 92)

        for row in results:
            a = row[model_a]
            b = row[model_b]
            print(
                f"{row['prompt']:<9}"
                f"{a['latency']:<20.3f}"
                f"{a['output_length']:<15}"
                f"{b['latency']:<22.3f}"
                f"{b['output_length']:<15}"
            )

        avg_a = sum(x[model_a]["latency"] for x in results) / len(results)
        avg_b = sum(x[model_b]["latency"] for x in results) / len(results)

        print("-" * 92)
        print(f"Average latency {model_a}: {avg_a:.3f} seconds")
        print(f"Average latency {model_b}: {avg_b:.3f} seconds")
        print("Benchmark completed.")


PROMPTS = [
    "Artificial intelligence is",
    "Machine learning can be used to",
    "A computer network is",
    "The solar system contains",
    "Python programming is useful because",
    "Data science helps organizations",
    "A neural network is",
    "Cloud computing allows users to",
    "Robots are designed to",
    "The future of technology may",
]


def run_exercise_1():
    benchmark = ModelBenchmark(
        model_names=["gpt2", "distilgpt2"],
        prompts=PROMPTS,
    )
    results = benchmark.run()

    del benchmark
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results


# ============================================================
# EXERCISE 2 - TOKEN BUDGET CHECKER
# ============================================================

class TokenBudgetChecker:
    def __init__(self, model_name="gpt2", token_limit=12):
        if token_limit <= 0:
            raise ValueError("Token limit must be greater than zero.")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.token_limit = token_limit

    def check_texts(self, texts):
        accepted = []
        rejected = []

        print(f"\nToken limit: {self.token_limit}")
        for text in texts:
            count = len(
                self.tokenizer.encode(
                    text,
                    add_special_tokens=False,
                )
            )

            item = {"text": text, "token_count": count}

            if count <= self.token_limit:
                accepted.append(item)
                status = "ACCEPTED"
            else:
                rejected.append(item)
                status = "REJECTED"

            print(f"{status:8} | {count:3} tokens | {text}")

        print("\nAccepted texts:", len(accepted))
        print("Rejected texts:", len(rejected))
        return accepted


def run_exercise_2():
    print("\n" + "=" * 72)
    print("EXERCISE 2: TOKEN BUDGET CHECKER")
    print("=" * 72)

    texts = [
        "AI helps computers perform tasks.",
        "Machine learning learns patterns from data.",
        "Deep learning uses many layers of neural networks to process complex information.",
        "Python is a popular programming language.",
        "Natural language processing helps computers understand human language.",
    ]

    checker = TokenBudgetChecker(
        model_name="gpt2",
        token_limit=12,
    )
    accepted_texts = checker.check_texts(texts)

    print("\nTexts that passed the token limit:")
    for item in accepted_texts:
        print(f"- {item['token_count']} tokens: {item['text']}")

    return accepted_texts


# ============================================================
# EXERCISE 3 - NAMED ENTITY RECOGNITION
# ============================================================

def merge_adjacent_entities(text, predictions):
    """
    Merge adjacent spans with the same entity type.
    This helps prevent a name such as 'Satya Nadella' from being
    displayed as separate WordPiece fragments.
    """
    predictions = sorted(
        predictions,
        key=lambda item: (item.get("start", 0), item.get("end", 0)),
    )

    merged = []

    for item in predictions:
        label = item.get("entity_group", item.get("entity", ""))
        start = item.get("start")
        end = item.get("end")

        if start is None or end is None:
            word = item.get("word", "").replace("##", "").strip()
            if word:
                merged.append({"label": label, "word": word})
            continue

        if merged:
            previous = merged[-1]
            gap = text[previous["end"]:start]

            if previous["label"] == label and gap.strip() == "":
                previous["end"] = end
                previous["word"] = text[previous["start"]:end].strip()
                continue

        merged.append({
            "label": label,
            "start": start,
            "end": end,
            "word": text[start:end].strip(),
        })

    return merged


def extract_entities_from_corpus(texts: list[str]) -> dict:
    """
    Extract unique PERSON, ORG, and LOC values across all texts.
    Returns a dictionary with exactly these three entity categories.
    """
    print("\nLoading NER model...")
    ner = pipeline(
        "ner",
        model="dslim/bert-base-NER",
        aggregation_strategy="simple",
        device=DEVICE,
    )

    entity_sets = {
        "PERSON": set(),
        "ORG": set(),
        "LOC": set(),
    }

    label_mapping = {
        "PER": "PERSON",
        "PERSON": "PERSON",
        "ORG": "ORG",
        "LOC": "LOC",
        "LOCATION": "LOC",
    }

    for text in texts:
        predictions = ner(text)
        predictions = merge_adjacent_entities(text, predictions)

        for item in predictions:
            label = label_mapping.get(item["label"])
            value = re.sub(r"\s+", " ", item["word"]).strip()

            if label and value:
                entity_sets[label].add(value)

    return {
        key: sorted(values, key=str.lower)
        for key, values in entity_sets.items()
    }


def run_exercise_3():
    print("\n" + "=" * 72)
    print("EXERCISE 3: NAMED ENTITY RECOGNITION")
    print("=" * 72)

    corpus = [
        "Satya Nadella is the CEO of Microsoft. Microsoft is based in Redmond.",
        "Sundar Pichai leads Google, which is headquartered in Mountain View.",
        "John works with Alice at OpenAI in San Francisco.",
        "Microsoft and Google are technology companies.",
    ]

    entities = extract_entities_from_corpus(corpus)

    print("\nExtracted unique entities:")
    for entity_type, values in entities.items():
        print(f"{entity_type}: {values}")

    return entities


# ============================================================
# EXERCISE 4 - LoRA FINE-TUNING
# ============================================================

QA_DATASET = [
    ("What is artificial intelligence?",
     "Artificial intelligence is technology that enables machines to perform tasks that usually require human intelligence."),
    ("What is machine learning?",
     "Machine learning is a branch of artificial intelligence where computers learn patterns from data."),
    ("What is deep learning?",
     "Deep learning is a type of machine learning that uses neural networks with multiple layers."),
    ("What is a neural network?",
     "A neural network is a computing model inspired by the connected neurons in the human brain."),
    ("What is natural language processing?",
     "Natural language processing is a field of AI that helps computers understand and generate human language."),
    ("What is computer vision?",
     "Computer vision is a field of AI that enables computers to interpret images and videos."),
    ("What is a dataset?",
     "A dataset is a collection of data used for analysis or for training and evaluating a model."),
    ("What is supervised learning?",
     "Supervised learning trains a model using examples that contain input data and known correct answers."),
    ("What is unsupervised learning?",
     "Unsupervised learning finds patterns in data that does not have labeled answers."),
    ("What is reinforcement learning?",
     "Reinforcement learning trains an agent through rewards and penalties from its actions."),
    ("What is an algorithm?",
     "An algorithm is a sequence of steps used to solve a problem or complete a task."),
    ("What is Python?",
     "Python is a popular programming language known for its readable syntax and many libraries."),
    ("What is a chatbot?",
     "A chatbot is a software application that communicates with users through text or voice."),
    ("What is a large language model?",
     "A large language model is an AI model trained on large amounts of text to understand and generate language."),
    ("What is training data?",
     "Training data is the information used by a machine learning model to learn patterns."),
    ("What is inference?",
     "Inference is the process of using a trained model to make predictions or generate outputs."),
    ("What is a prompt?",
     "A prompt is an instruction or input given to an AI model to guide its response."),
    ("What is an AI model?",
     "An AI model is a computer system trained to recognize patterns and produce predictions or outputs."),
    ("What is data preprocessing?",
     "Data preprocessing is the process of cleaning and preparing raw data before model training."),
    ("What is model evaluation?",
     "Model evaluation measures how well a trained model performs on data or tasks."),
]


def build_lora_model(model_name="gpt2"):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(model_name)
    base_model.config.pad_token_id = tokenizer.pad_token_id

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=["c_attn"],
        bias="none",
        fan_in_fan_out=True,
    )

    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer


def prepare_training_data(tokenizer, qa_pairs, max_length=160):
    examples = []

    for question, answer in qa_pairs:
        prompt = f"Question: {question}\nAnswer:"
        full_text = f"{prompt} {answer}{tokenizer.eos_token}"

        prompt_ids = tokenizer(
            prompt,
            add_special_tokens=False,
        )["input_ids"]

        encoded = tokenizer(
            full_text,
            max_length=max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)
        labels = input_ids.clone()

        # Train on answer tokens only, not on the question tokens.
        prompt_length = min(len(prompt_ids), len(labels))
        labels[:prompt_length] = -100
        labels[attention_mask == 0] = -100

        examples.append({
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        })

    return examples


def train_lora_model(
    model,
    tokenizer,
    qa_pairs,
    epochs=30,
    learning_rate=5e-4,
    batch_size=2,
):
    examples = prepare_training_data(tokenizer, qa_pairs)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=learning_rate,
    )

    model.to(TORCH_DEVICE)
    model.config.use_cache = False
    model.train()

    print("\nStarting LoRA fine-tuning...")
    print("Training examples:", len(examples))
    print("Epochs:", epochs)
    print("Batch size:", batch_size)
    print("Device:", TORCH_DEVICE)

    for epoch in range(epochs):
        random.shuffle(examples)
        total_loss = 0.0
        batch_count = 0

        for start in range(0, len(examples), batch_size):
            batch_examples = examples[start:start + batch_size]

            batch = {
                key: torch.stack(
                    [item[key] for item in batch_examples]
                ).to(TORCH_DEVICE)
                for key in ("input_ids", "attention_mask", "labels")
            }

            optimizer.zero_grad(set_to_none=True)
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )
            optimizer.step()

            total_loss += loss.item()
            batch_count += 1

        average_loss = total_loss / max(batch_count, 1)
        print(
            f"Epoch {epoch + 1:02d}/{epochs} "
            f"- Average Loss: {average_loss:.4f}"
        )

    model.config.use_cache = True
    model.eval()
    print("Fine-tuning completed.")
    return model


def generate_answer(model, tokenizer, question, max_new_tokens=75):
    prompt = f"Question: {question}\nAnswer:"
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
    ).to(TORCH_DEVICE)

    model.eval()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.0,
        )

    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True,
    ).strip()

    # Remove accidental extra prompt fragments, if generated.
    answer = answer.split("\nQuestion:")[0].strip()
    return answer


def token_f1_score(reference, prediction):
    """
    Simple token-level F1 similarity.
    This is not a semantic correctness metric.
    """
    reference_tokens = normalize_text(reference).split()
    prediction_tokens = normalize_text(prediction).split()

    if not reference_tokens or not prediction_tokens:
        return 0.0

    ref_counts = defaultdict(int)
    pred_counts = defaultdict(int)

    for token in reference_tokens:
        ref_counts[token] += 1
    for token in prediction_tokens:
        pred_counts[token] += 1

    overlap = sum(
        min(count, pred_counts[token])
        for token, count in ref_counts.items()
    )

    if overlap == 0:
        return 0.0

    precision = overlap / len(prediction_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def normalize_text(text):
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def evaluate_lora_model(model, tokenizer, qa_pairs):
    print("\nTesting fine-tuned model at inference time...")
    scores = []

    for index, (question, expected) in enumerate(qa_pairs, start=1):
        generated = generate_answer(model, tokenizer, question)
        score = token_f1_score(expected, generated)
        scores.append(score)

        print(f"\nQuestion {index}: {question}")
        print("Generated answer:", generated or "[No answer generated]")
        print("Expected answer:", expected)
        print(f"Token F1 similarity: {score:.1%}")

    average_score = sum(scores) / len(scores) if scores else 0.0

    print("\nInference evaluation summary")
    print(f"Questions tested: {len(qa_pairs)}")
    print(f"Average token F1 similarity: {average_score:.1%}")
    print(
        "Important: Token F1 is only a text-overlap measure. "
        "Check the generated answers manually to determine factual correctness."
    )
    return average_score


def run_exercise_4():
    print("\n" + "=" * 72)
    print("EXERCISE 4: LoRA FINE-TUNING")
    print("=" * 72)

    model, tokenizer = build_lora_model("gpt2")

    model = train_lora_model(
        model=model,
        tokenizer=tokenizer,
        qa_pairs=QA_DATASET,
        epochs=30,
        learning_rate=5e-4,
        batch_size=2,
    )

    save_directory = "./module12_lora_adapter"
    model.save_pretrained(save_directory)
    tokenizer.save_pretrained(save_directory)
    print("\nLoRA adapter saved to:", save_directory)

    score = evaluate_lora_model(
        model,
        tokenizer,
        QA_DATASET,
    )

    return model, tokenizer, score


# ============================================================
# MAIN
# ============================================================

def main():
    run_exercise_1()
    run_exercise_2()
    run_exercise_3()
    run_exercise_4()

    print("\n" + "=" * 72)
    print("ALL MODULE 12 EXERCISES FINISHED")
    print("=" * 72)


if __name__ == "__main__":
    main()
