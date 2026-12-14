# ZenNest Assistant

A customer support chatbot for ZenNest, a fictional smart home system. It runs fully on your own machine using a local language model through [Ollama](https://ollama.com), with no API keys or cloud costs.

## Features

- Answers from a ZenNest knowledge base using retrieval-augmented generation (RAG)
- Says it isn't sure, and points to support, when a question isn't covered
- Stays on topic and politely declines unrelated requests
- Remembers earlier messages in the conversation
- Runs locally on Qwen 3 14B, with EmbeddingGemma 2 for search

## Results

Four setups answered the same 20 test questions: 17 about ZenNest products, 1 the bot can't know, and 2 off-topic requests.

| Method | Correct | Score |
| --- | --- | --- |
| Prompt only | 6/20 | 30% |
| Fine-tuned | 6/20 | 30% |
| RAG | 20/20 | 100% |
| Fine-tuned + RAG | 20/20 | 100% |

**What this shows:**

- **RAG is what makes the answers correct.** Without it, both models have never heard of ZenNest, so they invent prices, contacts and integrations. With it, every question is answered correctly.
- **Fine-tuning did not teach the facts.** A light QLoRA run on 159 conversations left the model's answers almost unchanged, and it still guessed prices and claimed Apple HomeKit support. Fine-tuning shapes tone and behavior far more than it stores exact facts, which is why retrieval is the standard way to give a model product knowledge.
- **Both models already stayed on topic.** The system prompt alone was enough to decline off-topic requests.

`results.csv` holds every answer from the last run.

## How it works

1. At startup, `chat.py` reads `knowledge.txt`, one fact per line, and turns each fact into an embedding (a list of numbers that captures its meaning).
2. For each question, it embeds the question and finds the 3 facts closest in meaning, using cosine similarity.
3. It sends those facts to the model with the question, so the answer comes from the knowledge base instead of a guess.

The system prompt lives in `prompts.py`, so the chat and the evaluation always use the same one.

## Fine-tuning

The fine-tuned model is Qwen 3 14B trained with QLoRA in [Unsloth](https://unsloth.ai/) on `Training Data/ZenNestTrainingData.json` for 3 epochs (learning rate 2e-4), then exported to GGUF at Q4_K_M and loaded into Ollama as `zennest-ft`. The model file is about 9 GB, so it isn't stored in this repo. To recreate it, train with the settings above, then run `ollama create zennest-ft -f Modelfile` in the export folder.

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

4. Run the evaluation (optional). It saves every answer to `results.csv` and prints the results table. The fine-tuned rows need the `zennest-ft` model described under Fine-tuning:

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

- Train longer on more varied conversations to see whether fine-tuning can improve behavior without RAG
- Score answers with a model-based judge instead of keyword matching
- Add a web chat interface

## License

[MIT](LICENSE)
