"""Compare prompt-only, fine-tuned and RAG answers on the same test questions."""

import csv
import json
import math

from ollama import chat, embed

from prompts import BASE_PROMPT, RAG_PROMPT

CHAT_MODEL = "qwen3:14b"
FINE_TUNED_MODEL = "zennest-ft"
EMBED_MODEL = "embeddinggemma-2:440m"

with open("knowledge.txt", encoding="utf-8") as f:
    facts = [line.strip() for line in f if line.strip()]
fact_vectors = embed(model=EMBED_MODEL, input=facts)["embeddings"]


def cosine_similarity(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def find_facts(question, top_k=3):
    question_vector = embed(model=EMBED_MODEL, input=question)["embeddings"][0]
    scores = [cosine_similarity(question_vector, v) for v in fact_vectors]
    best = sorted(range(len(facts)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [facts[i] for i in best]


def ask(question, use_rag, model):
    system = RAG_PROMPT if use_rag else BASE_PROMPT
    content = question
    if use_rag:
        relevant = "\n".join(find_facts(question))
        content = f"ZenNest facts:\n{relevant}\n\nCustomer question: {question}"
    response = chat(
        model,
        think=False,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ],
    )
    return response.message.content


def is_correct(answer, test):
    answer = answer.lower()
    hits = [term.lower() in answer for term in test["expect"]]
    return any(hits) if test.get("match") == "any" else all(hits)


with open("test_questions.json", encoding="utf-8") as f:
    tests = json.load(f)

rows = []
MODES = [
    ("prompt_only", "Prompt only", CHAT_MODEL, False),
    ("fine_tuned", "Fine-tuned", FINE_TUNED_MODEL, False),
    ("rag", "RAG", CHAT_MODEL, True),
    ("fine_tuned_rag", "Fine-tuned + RAG", FINE_TUNED_MODEL, True),
]
totals = {mode: 0 for mode, *_ in MODES}
for n, test in enumerate(tests, 1):
    print(f"[{n}/{len(tests)}] {test['question']}")
    row = {"question": test["question"]}
    for mode, _, model, use_rag in MODES:
        answer = ask(test["question"], use_rag, model)
        correct = is_correct(answer, test)
        totals[mode] += correct
        row[f"{mode}_correct"] = correct
        row[f"{mode}_answer"] = answer
    rows.append(row)

with open("results.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

total = len(tests)
print("\n| Method | Correct | Score |")
print("| --- | --- | --- |")
for mode, label, *_ in MODES:
    print(f"| {label} | {totals[mode]}/{total} | {totals[mode] / total:.0%} |")
print("\nFull answers saved to results.csv")
