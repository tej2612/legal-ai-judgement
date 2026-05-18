# Legal AI Judgement Prediction

> **Predicting Legal Judgements via Domain-Adaptive LLMs and Retrieval-Augmented Reasoning**

A unified, full-stack legal AI platform combining two research approaches for predicting case outcomes — one for **US federal cases** and one for **Indian Supreme Court cases** — using domain-adapted LLaMA-3 8B models and Qdrant-powered RAG pipelines.

---

## 📐 Architecture

```
legal-ai-judgement/
├── src/
│   ├── config.py                  # Centralised settings (env-driven)
│   ├── models/
│   │   └── llm_loader.py          # LLaMA-3 + LoRA loader (local adapters)
│   ├── rag/
│   │   ├── vector_store.py        # Unified Qdrant client (both approaches)
│   │   ├── us_rag.py              # Approach 1: US law RAG pipeline
│   │   └── indian_rag.py          # Approach 2: Indian IPC RAG pipeline
│   ├── data/                      # Data loading utilities
│   └── evaluation/                # ROUGE / BERTScore evaluation
├── backend/
│   ├── main.py                    # FastAPI application
│   └── api/routes/
│       ├── health.py              # Liveness + Qdrant health
│       ├── predict.py             # POST /api/predict
│       └── vectordb.py            # Vector DB management endpoints
├── scripts/
│   ├── train_approach1.py         # LoRA fine-tune on US case data
│   ├── train_approach2.py         # Pre-train + LoRA fine-tune on Indian data
│   └── build_vectordb.py          # Index law data into Qdrant
├── frontend/                      # Vite + React + CSS dashboard
├── data/
│   ├── us_laws/                   # US Code JSON (place files here)
│   └── indian_laws/               # IPC PDF (place file here)
├── checkpoints/                   # Local LoRA adapter weights (git-ignored)
├── pyproject.toml
└── .env.example
```

---

## 🧠 Research Approaches

| | Approach 1 — US Cases | Approach 2 — Indian SC Cases |
|---|---|---|
| **Jurisdiction** | United States Federal | Indian Supreme Court |
| **Base Model** | LLaMA-3 8B | LLaMA-3 8B |
| **Adaptation** | LoRA fine-tuning | Continuous pre-training → LoRA fine-tuning |
| **Training Data** | 250 US case summaries (Alpaca format) | 1,562 Indian SC summaries → 403 IPC-augmented |
| **Knowledge Base** | US Code (JSON) | Indian Penal Code (PDF) |
| **Vector DB** | Qdrant (`us_laws` collection) | Qdrant (`indian_laws` collection) |
| **Embedding Model** | `all-MiniLM-L6-v2` | `all-MiniLM-L6-v2` |
| **Faithfulness** | 0.72 | 0.71 |
| **ROUGE-1** | 0.50 | 0.48 |
| **BERTScore** | 0.90 | 0.89 |

---

## ⚙️ Setup

### Prerequisites

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- [Qdrant](https://qdrant.tech/documentation/quick-start/) running locally (`docker run -p 6333:6333 qdrant/qdrant`)
- CUDA GPU with ≥ 16 GB VRAM for inference (A100/V100/RTX 3090+)
- HuggingFace access to `meta-llama/Meta-Llama-3-8B`

### Install

```bash
# Clone
git clone https://github.com/<your-username>/legal-ai-judgement.git
cd legal-ai-judgement

# Install with uv
uv sync

# Or with pip
pip install -e .
```

### Configure

```bash
cp .env.example .env
# Edit .env — set APPROACH1_ADAPTER_PATH and APPROACH2_ADAPTER_PATH to your local checkpoint dirs
```

### Model Weights

> ⚠️ The fine-tuned LoRA adapter weights are **not on HuggingFace** yet.  
> Train your own adapters using the scripts below, or contact the authors for the checkpoint files.

```bash
# Approach 1 — fine-tune on US case data
python scripts/train_approach1.py \
    --data data/us_laws/finetune_data.json \
    --output checkpoints/approach1_lora

# Approach 2 — pre-train on Indian SC corpus
python scripts/train_approach2.py --phase pretrain \
    --data data/indian_laws/pretrain_corpus.txt \
    --output checkpoints/approach2_pretrained

# Approach 2 — fine-tune with IPC-augmented data
python scripts/train_approach2.py --phase finetune \
    --base_model checkpoints/approach2_pretrained \
    --data data/indian_laws/finetune_data.json \
    --output checkpoints/approach2_lora
```

### Index Law Data into Qdrant

```bash
# Start Qdrant first
docker run -p 6333:6333 qdrant/qdrant

# Index US laws
python scripts/build_vectordb.py --approach us --data data/us_laws/us_laws.json

# Index Indian Penal Code
python scripts/build_vectordb.py --approach indian --data data/indian_laws/Indian_Penal_Code.pdf
```

---

## 🚀 Running the Backend

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive API docs: http://localhost:8000/docs

### Example API Call

```bash
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "case_text": "The defendant, accused of theft under IPC Section 379, was found in possession of...",
    "approach": "indian",
    "top_k": 5
  }'
```

---

## 🖥️ Running the Frontend

```bash
cd frontend
npm install
npm run dev
# Open http://localhost:5173
```

---

## 📊 Evaluation

```bash
python scripts/evaluate.py \
    --approach us \
    --predictions data/us_laws/approach1_predictions.json
```

---

## 📄 License

MIT — see [LICENSE](LICENSE).

---

## 🙏 Acknowledgements

- [Unsloth](https://github.com/unslothai/unsloth) for fast LLaMA fine-tuning
- [Qdrant](https://qdrant.tech) for the vector database
- [LangChain](https://www.langchain.com) for RAG orchestration
- [HuggingFace](https://huggingface.co) for model hosting and datasets
