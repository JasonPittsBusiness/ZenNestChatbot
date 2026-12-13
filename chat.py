from ollama import chat

messages = [
    {
        "role": "system",
        "content": "You are the ZenNest Assistant, a helpful and friendly chatbot that helps customers with their ZenNest smart home system.",
    },
]

while True:
    user_input = input("Chat with history: ")
    response = chat(
        "qwen3:14b",
        messages=[*messages, {"role": "user", "content": user_input}],
    )

    # Add the response to the messages to maintain the history
    messages += [
        {"role": "user", "content": user_input},
        {"role": "assistant", "content": response.message.content},
    ]
    print(response.message.content + "\n")
