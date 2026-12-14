# ZenNest Assistant

A customer support chatbot for ZenNest, a fictional smart home system. It runs fully on your own machine using a local language model through [Ollama](https://ollama.com), with no API keys or cloud costs.

> This project is being rebuilt. It started as an OpenAI fine-tuning tutorial and is moving to local models. See the open issues for the roadmap.

## Features

- Answers from a ZenNest knowledge base using retrieval-augmented generation (RAG)
- Says it isn't sure, and points to support, when a question isn't covered
- Stays on topic and politely declines unrelated requests
- Remembers earlier messages in the conversation
- Runs locally on Qwen 3 14B, with EmbeddingGemma 2 for search

## Results

Both versions answered the same 20 test questions: 17 about ZenNest products, 1 the bot can't know, and 2 off-topic requests.

| Method | Correct | Score |
| --- | --- | --- |
| Prompt only | 6/20 | 30% |
| RAG | 20/20 | 100% |

Without RAG, the model has never heard of ZenNest, so it guesses prices, contacts and integrations. With RAG, it looks up the closest facts first and answers every question correctly.

## How it works

1. At startup, `chat.py` reads `knowledge.txt`, one fact per line, and turns each fact into an embedding (a list of numbers that captures its meaning).
2. For each question, it embeds the question and finds the 3 facts closest in meaning, using cosine similarity.
3. It sends those facts to the model with the question, so the answer comes from the knowledge base instead of a guess.

The system prompt lives in `prompts.py`, so the chat and the evaluation always use the same one.

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com/download)
- A GPU with about 12 GB of VRAM or more is recommended

## Setup

1. Download the models:

   ```powershell
   ollama pull qwen3:14b
   ollama pull embeddinggemma-2:440m
   ```

2. Create a virtual environment and install dependencies:

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

   On macOS or Linux, activate with `source .venv/bin/activate`.

3. Start the chat:

   ```powershell
   python chat.py
   ```

4. Run the evaluation (optional). It saves every answer to `results.csv` and prints the results table:

   ```powershell
   python eval.py
   ```

## Project files

- `chat.py`: the chat app
- `prompts.py`: the shared system prompts
- `knowledge.txt`: ZenNest product facts used for RAG
- `eval.py` and `test_questions.json`: the evaluation and its 20 test questions
- `Training Data/ZenNestTrainingData.json`: 159 example support conversations, for fine-tuning

## Roadmap

- Fine-tune Qwen 3 locally with LoRA and add it to the results table

## License

[MIT](LICENSE)
