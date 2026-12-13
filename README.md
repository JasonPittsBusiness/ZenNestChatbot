# ZenNest Assistant

A customer support chatbot for ZenNest, a fictional smart home system. It runs fully on your own machine using a local language model through [Ollama](https://ollama.com), with no API keys or cloud costs.

> This project is being rebuilt. It started as an OpenAI fine-tuning tutorial and is moving to local models. See the open issues for the roadmap.

## Features

- Chats as the ZenNest Assistant using a system prompt
- Remembers earlier messages in the conversation
- Runs locally on Qwen 3 14B

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com/download)
- A GPU with about 12 GB of VRAM or more is recommended

## Setup

1. Download the model:

   ```powershell
   ollama pull qwen3:14b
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

## Training data

The `Training Data` folder holds 260 example support conversations used for testing and fine-tuning:

- `ZenNestTrainingData.json`: the main, higher-quality set (160 conversations)
- `ZenHomeTrainingData.json`: a lower-quality set (100 conversations) kept for comparison

## Roadmap

- Look up ZenNest product knowledge before answering (RAG)
- Fine-tune Qwen 3 locally with LoRA
- Compare prompt-only, RAG and fine-tuned answers on the same test questions

## License

[MIT](LICENSE)
