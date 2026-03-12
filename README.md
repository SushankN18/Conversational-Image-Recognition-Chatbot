# Conversational-Plant-Pathology

A multimodal AI system for **plant disease diagnosis** that combines vision transformers, large language models, and retrieval-augmented generation to analyze leaf images and engage in natural, context-aware conversations. Upload a photo of a diseased plant leaf, and the system identifies the disease, retrieves relevant knowledge, and provides actionable treatment recommendations through an interactive chat interface.

---

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Download Models](#download-models)
  - [Prepare Data](#prepare-data)
  - [Run the Application](#run-the-application)
- [Pipeline Overview](#pipeline-overview)
- [Evaluation](#evaluation)
- [API Endpoints](#api-endpoints)
- [Configuration](#configuration)
- [Contributing](#contributing)
- [License](#license)

---

## Features

- **CLIP-Based Disease Classification** — Fine-tuned CLIP ViT-B/32 classifier covering **115 plant disease classes** across multiple crop species
- **BLIP-2 Image Captioning** — Generates natural language descriptions of leaf images for enhanced context
- **SAM Segmentation** — Segment Anything Model (ViT-H) isolates diseased regions for focused analysis
- **LLaMA Chat Agent** — QLoRA fine-tuned LLaMA (7B/8B) provides expert-level conversational responses about plant diseases, symptoms, and treatments
- **RAG-Powered Knowledge Retrieval** — FAISS vector index over a curated plant pathology corpus for grounded, fact-based answers
- **Multi-Turn Conversations** — Maintains session context for follow-up questions and deeper exploration
- **Modern Web Interface** — React-based frontend with real-time image upload, chat, and segmentation visualization
- **FastAPI Backend** — Async REST API with session management and Redis-backed state

---

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     React Frontend                           │
│  (Image Upload · Chat Interface · Segmentation Viewer)       │
└──────────────────────┬───────────────────────────────────────┘
                       │ REST API
┌──────────────────────▼───────────────────────────────────────┐
│                   FastAPI Backend                             │
│              (Session Management · API Routes)                │
└──────────────────────┬───────────────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────────────┐
│              PlantDiagnosisPipeline (LangGraph)               │
│                                                               │
│  ┌─────────────┐   ┌──────────────┐   ┌────────────────────┐ │
│  │   Vision     │──▶│  Retriever   │──▶│    Chat Agent      │ │
│  │             │   │              │   │                    │ │
│  │ • CLIP      │   │ • FAISS      │   │ • LLaMA (QLoRA)   │ │
│  │ • BLIP-2    │   │ • Corpus     │   │ • Context-aware    │ │
│  │ • SAM       │   │ • Knowledge  │   │ • Multi-turn       │ │
│  └─────────────┘   └──────────────┘   └────────────────────┘ │
└──────────────────────────────────────────────────────────────┘
```

---

## Tech Stack

| Layer        | Technology                                                          |
|--------------|---------------------------------------------------------------------|
| **Vision**   | CLIP ViT-B/32, BLIP-2, SAM ViT-H                                   |
| **LLM**      | LLaMA 2 7B / LLaMA 3 8B (GGUF quantized), QLoRA fine-tuning (PEFT) |
| **RAG**      | FAISS vector index, sentence-transformers, curated disease corpus    |
| **Backend**  | FastAPI, Uvicorn, Redis, Pydantic                                   |
| **Frontend** | React, TypeScript (TSX components)                                  |
| **ML Infra** | PyTorch, Hugging Face Transformers, Accelerate, bitsandbytes        |
| **Tooling**  | pyngrok (tunneling), nest-asyncio, aiofiles                         |

---

## Project Structure

```
Conversational-Image-Recognition-Chatbot/
│
├── src/                          # Backend source code
│   ├── api/                      # FastAPI routes & application entry
│   │   └── app.py
│   ├── controller/               # Configuration & logging
│   │   ├── config.py
│   │   └── logger.py
│   ├── vision/                   # Vision modules
│   │   ├── clip_classifier.py    # CLIP disease classifier
│   │   └── blip_captioner.py     # BLIP-2 image captioning
│   ├── retriever/                # RAG retrieval engine
│   │   └── retriever_agent.py    # FAISS-based document retrieval
│   ├── llm/                      # LLM chat agent
│   │   └── chat_agent.py         # LLaMA conversational agent
│   ├── main.py                   # PlantDiagnosisPipeline (LangGraph orchestration)
│   ├── models/                   # Model weights (not tracked in git)
│   │   ├── vision/               # CLIP classifier, SAM weights
│   │   └── llm/                  # LLaMA GGUF models, QLoRA checkpoints
│   └── tests/                    # Test suite
│
├── frontend/                     # React frontend application
│   └── components/               # TSX UI components
│
├── data/                         # Datasets & processed files
│   ├── raw/images/train/         # Raw leaf disease images
│   └── processed/
│       ├── clip/train.csv        # CLIP training labels
│       ├── llm/train.jsonl       # LLM fine-tuning data
│       ├── blip2/captions.csv    # BLIP-2 generated captions
│       ├── rag/                  # RAG corpus & FAISS index
│       │   ├── corpus.jsonl
│       │   ├── vector_index.bin
│       │   └── docs_store.json
│       └── disease_knowledge.json
│
├── debug_system.py               # System diagnostic tool
├── requirements.txt              # Python dependencies
└── LICENSE                       # MIT License
```

---

## Getting Started

### Prerequisites

- **Python** 3.9+
- **CUDA-compatible GPU** recommended (CPU inference supported but slower)
- **Redis** server (for session management)
- **Node.js** 18+ (for frontend)
- ~20 GB disk space for model weights

### Installation

1. **Clone the repository**

2. **Create a virtual environment**

```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

### Download Models

Download the following model weights and place them in the appropriate directories:

| Model                | Path                                              | Source                                      |
|----------------------|---------------------------------------------------|---------------------------------------------|
| CLIP ViT-B/32        | Auto-downloaded via Hugging Face                  | `openai/clip-vit-base-patch32`              |
| CLIP Classifier Head | `src/models/vision/clip_classifier.pt`            | Trained on plant disease dataset            |
| SAM ViT-H            | `src/models/vision/sam_vit_h_4b8939.pth`          | [SAM Repository](https://github.com/facebookresearch/segment-anything) |
| LLaMA 2 7B (GGUF)    | `src/models/llm/llama-2-7b-chat.Q4_0.gguf`       | Hugging Face (TheBloke)                     |
| LLaMA 3 8B (GGUF)    | `src/models/llm/Meta-Llama-3-8B-Instruct.Q4_K_M.gguf` | Hugging Face (QuantFactory)           |

### Prepare Data

1. Extract the plant disease image dataset into `data/raw/images/train/`
2. Ensure `data/processed/clip/train.csv` contains image paths and labels
3. Build the RAG corpus and FAISS index (or extract from `data.zip`)

### Run the Application

**Backend:**

```bash
uvicorn src.api.app:app --host 0.0.0.0 --port 8000 --reload
```

**Frontend:**

```bash
cd frontend
npm install
npm run dev
```

The application will be available at `http://localhost:3000` (frontend) and `http://localhost:8000` (API).

---

## Pipeline Overview

The `PlantDiagnosisPipeline` orchestrates three stages using a LangGraph-style directed flow:

### 1. Vision Stage
- **CLIP Classifier** encodes the uploaded image and predicts the top disease classes (115 classes)
- **BLIP-2 Captioner** generates a natural-language description of the leaf image
- **SAM Segmentation** (optional) isolates the diseased region for focused analysis

### 2. Retrieval Stage
- The predicted disease label is used to query the **FAISS vector index**
- Top-k relevant documents are retrieved from the curated plant pathology **corpus**
- The **disease knowledge base** supplements with structured disease information

### 3. Chat Stage
- The **QLoRA fine-tuned LLaMA** model receives:
  - The user's question
  - CLIP classification results
  - BLIP-2 image caption
  - Retrieved RAG context
  - Conversation history (multi-turn)
- Generates a grounded, informative response about the plant disease

---

## Evaluation

### CLIP Classifier

Evaluated on a stratified 80/20 train-test split across **115 disease classes** and **1,831 test samples**:

| Metric          | Score  | vs. Random Baseline (0.87%) |
|-----------------|--------|-----------------------------|
| **Top-1 Accuracy** | 12.62% | 14.5x better               |
| **Top-3 Accuracy** | 27.85% | 32.0x better               |
| **Top-5 Accuracy** | 37.36% | 43.0x better               |

> **Note:** The high class count (115 fine-grained disease categories) makes this a challenging classification task. Top-5 accuracy of 37.36% indicates strong discriminative ability relative to the random baseline.

### LLaMA Fine-Tuning (QLoRA)

- **Method:** QLoRA (4-bit quantization + LoRA adapters)
- **Training:** ~110 steps with gradient accumulation (effective batch size 32)
- **Memory Savings:** ~71% reduction via GGUF Q4 quantization (16 GB → ~4.7 GB)


## API Endpoints

The FastAPI backend exposes REST endpoints for image analysis and chat:

| Method | Endpoint            | Description                                      |
|--------|---------------------|--------------------------------------------------|
| POST   | `/analyze`          | Upload an image for disease classification       |
| POST   | `/chat`             | Send a message in the conversation context       |
| GET    | `/session/{id}`     | Retrieve session state                           |
| POST   | `/segment`          | Generate SAM segmentation mask for an image      |

> Explore the interactive API docs at `http://localhost:8000/docs` once the server is running.

---

## Configuration

Application settings are managed through `src/controller/config.py` using Pydantic Settings. Key configurable paths include:

- `MODEL_LLM_PATH` — Path to the LLaMA GGUF model
- `MODEL_CLIP_PATH` — Path to the trained CLIP classifier head
- BLIP model is auto-downloaded by Hugging Face using the configured repo ID

---


## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  Built with PyTorch, Hugging Face Transformers, FastAPI, and React
</p>
