# Medical-Llama3-8B Chatbot

A local Gradio chatbot using the Hugging Face model `ruslanmv/Medical-Llama3-8B`.

> **Medical safety:** This is an educational prototype, not a medical device or clinical decision-support system. It cannot diagnose, prescribe, or replace a qualified healthcare professional. Model outputs may be inaccurate or incomplete. Do not enter identifiable or confidential health information. Emergency keyword routing is a basic safeguard, not a reliable triage system.

## 1. Hardware and platform reality

The original repository contains an approximately 8B-parameter BF16 model. BF16 weights alone are roughly 16 GB before runtime overhead. This project configures 4-bit NF4 loading and reserves some GPU memory for inference.

An 8 GB GPU is **not guaranteed** to be sufficient. The model may still run out of VRAM, or CPU offloading may be slow and require substantial system RAM. The default memory cap leaves some VRAM headroom. If loading fails, use a larger GPU or a compatible GGUF quantized build with llama.cpp. Do not switch model IDs without explicitly deciding to use that alternative.

The Transformers + bitsandbytes path is primarily intended for Linux with a compatible NVIDIA CUDA GPU. Native Windows bitsandbytes support can vary by release; for Windows/Kiro, WSL2 with Ubuntu and NVIDIA CUDA is the recommended route. If you have no compatible GPU, this project will stop with an actionable error rather than trying to load the full model in CPU memory.

## 2. Open in Kiro

1. Extract the ZIP.
2. In Kiro, choose **File → Open Folder** and select `medical_llama3_chatbot`.
3. Open a terminal in that folder.
4. Create and activate a virtual environment.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

For CUDA inference on Windows, use WSL2 Ubuntu and follow the Linux instructions below. Installing bitsandbytes directly on native Windows may not work with every version.

### Linux / WSL2 Ubuntu

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

## 3. Install PyTorch for your CUDA version

Use the official selector because the correct wheel depends on your driver/CUDA environment:

https://pytorch.org/get-started/locally/

Example (CUDA 12.4 wheel; confirm it matches your environment before using):

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
```

Then install project dependencies:

```bash
python -m pip install -r requirements.txt
```

## 4. Validate the environment

```bash
python -c "import torch; print('torch:', torch.__version__); print('cuda:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA GPU')"
python -c "import bitsandbytes, transformers, accelerate, gradio; print('Dependencies import successfully')"
```

For this 8B model, check free VRAM before loading:

```bash
nvidia-smi
```

## 5. Run the chatbot

```bash
python app.py
```

Open the local URL printed by Gradio, normally:

http://127.0.0.1:7860

The first launch downloads model files from Hugging Face and can take time. Keep a stable internet connection and sufficient disk space.

## 6. Hugging Face authentication

The model page currently identifies the repository as public. If Hugging Face rate limits or access controls require authentication, create a read token at:

https://huggingface.co/settings/tokens

Authenticate in the terminal:

```bash
hf auth login
```

Never commit tokens to Git, `.env`, screenshots, or source files.

## 7. Configuration

Copy `.env.example` to `.env` and edit values if needed. Settings are read from environment variables. To load `.env` automatically, install `python-dotenv` (included) and add `from dotenv import load_dotenv; load_dotenv()` at the top of `src/config.py`, before the `Settings` class is created.

For an 8 GB GPU, keep `GPU_MEMORY_LIMIT=7GiB` initially. Lower it if other processes use VRAM. CPU offload can make generation very slow.

## 8. Tests

```bash
pytest -q
```

The tests cover configuration defaults and basic emergency-keyword routing. They do **not** validate medical accuracy or clinical safety.

## 9. Project structure

```text
medical_llama3_chatbot/
├── app.py
├── src/
│   ├── config.py
│   ├── prompt.py
│   ├── safety.py
│   ├── model_loader.py
│   └── chatbot.py
├── tests/
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## 10. Model reference

- Model: https://huggingface.co/ruslanmv/Medical-Llama3-8B
- The model card describes it as a medical fine-tune of Meta Llama 3 8B and provides a Transformers loading example.
- Review the model repository's current license, model card, and upstream Llama terms before redistribution or deployment.

## 11. Known limitations and next steps

- No retrieval-augmented generation (RAG) or verified clinical knowledge base is included.
- No patient records, authentication, persistent chat storage, or analytics are included.
- Emergency detection is keyword-based and can miss emergencies or trigger on benign text.
- Generated answers can hallucinate. Do not use this prototype for diagnosis or treatment decisions.
- Before public deployment, add authentication, rate limits, privacy controls, audit logging, robust clinical safety evaluation, and expert review.
