import math

from ollama import chat, embed

CHAT_MODEL = "qwen3:14b"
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


messages = [
    {
        "role": "system",
        "content": "You are the ZenNest Assistant, a helpful and friendly chatbot that helps customers with their ZenNest smart home system. "
        "Answer using the ZenNest facts provided. If the facts do not cover the question, say you are not sure and suggest contacting ZenNest support. "
        "Never mention the facts or that information was provided to you. Answer as if you simply know it.",
    },
]

while True:
    user_input = input("You: ")
    relevant = "\n".join(find_facts(user_input))
    prompt = f"ZenNest facts:\n{relevant}\n\nCustomer question: {user_input}"

    response = chat(
        CHAT_MODEL, messages=[*messages, {"role": "user", "content": prompt}]
    )
    print("ZenNest Assistant:", response.message.content)

    messages += [
        {"role": "user", "content": user_input},
        {"role": "assistant", "content": response.message.content},
    ]
