<div align="center">

# 🎫 RAG Support Ticket Classifier

### Production-grade Retrieval-Augmented Generation system for e-commerce customer support

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector_DB-DC244C?style=for-the-badge&logo=qdrant&logoColor=white)](https://qdrant.tech)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-412991?style=for-the-badge&logo=openai&logoColor=white)](https://openai.com)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://docker.com)
[![RAGAS](https://img.shields.io/badge/RAGAS-Evaluated-00C853?style=for-the-badge)](https://docs.ragas.io)

<br/>

> Classifies customer support complaints and generates resolution steps using **hybrid retrieval** (Qdrant semantic search + TF-IDF keyword search) grounded generation via **GPT-4o-mini**, served through a **FastAPI REST API** and **Streamlit UI**.

<br/>

![Demo](https://img.shields.io/badge/Status-Production_Ready-00C853?style=flat-square)
![Vectors](https://img.shields.io/badge/KB_Size-500%2B_entries-blue?style=flat-square)
![Evaluation](https://img.shields.io/badge/RAGAS_Precision-0.98-00C853?style=flat-square)
![Relevancy](https://img.shields.io/badge/Answer_Relevancy-0.88-00C853?style=flat-square)

</div>

---

## 📋 Table of Contents

- [Architecture](#-architecture)
- [Key Design Decisions](#-key-design-decisions)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [RAGAS Evaluation Results](#-ragas-evaluation-results)
- [API Reference](#-api-reference)
- [Knowledge Base](#-knowledge-base)
- [Extending the Project](#-extending-the-project)

---

## 🏗 Architecture

```
╔══════════════════════════════════════════════════════════════════════════════╗
║                         INGESTION PIPELINE  (run once)                      ║
║                                                                              ║
║   knowledge_base.csv  ──►  OpenAI Embeddings  ──►  Qdrant Vector Store     ║
║        500+ rows           text-embedding-3-small      persistent on disk   ║
╚══════════════════════════════════════════════════════════════════════════════╝
                                        │
                                        │  vectors persisted across restarts
                                        ▼
╔══════════════════════════════════════════════════════════════════════════════╗
║                         QUERY PIPELINE  (per request)                        ║
║                                                                              ║
║  Customer Complaint (free text)                                              ║
║          │                                                                   ║
║          ├─────────────────────────────────────────────────┐                ║
║          │                                                 │                ║
║          ▼                                                 ▼                ║
║  ┌──────────────────────┐                   ┌─────────────────────────┐     ║
║  │   Semantic Search    │                   │    Keyword Search       │     ║
║  │                      │                   │                         │     ║
║  │  Embed query (cache) │                   │  TF-IDF transform       │     ║
║  │  Qdrant cosine sim   │                   │  Cosine similarity      │     ║
║  │  1536-d vectors      │                   │  10k vocab, 1-2 grams   │     ║
║  └──────────┬───────────┘                   └────────────┬────────────┘     ║
║             │  semantic_score                            │  keyword_score   ║
║             └──────────────────────┬───────────────────-┘                  ║
║                                    │                                        ║
║                          min-max normalize both                             ║
║                                    │                                        ║
║                    hybrid = α × semantic + (1-α) × keyword                 ║
║                           default α = 0.6                                   ║
║                                    │                                        ║
║                             top-k KB entries                                ║
║                                    │                                        ║
║                                    ▼                                        ║
║                    ┌───────────────────────────┐                            ║
║                    │      GPT-4o-mini           │                            ║
║                    │  temp=0.2, JSON mode       │                            ║
║                    │  grounded on KB context    │                            ║
║                    └─────────────┬─────────────┘                            ║
║                                  │                                          ║
║                    ┌─────────────▼─────────────┐                            ║
║                    │   Schema Validation        │                            ║
║                    │   _validate_and_coerce()   │                            ║
║                    └─────────────┬─────────────┘                            ║
║                                  │                                          ║
║               ┌──────────────────┼──────────────────┐                      ║
║               ▼                  ▼                  ▼                       ║
║        Streamlit UI         FastAPI REST        JSON Response               ║
║        (demo/user)         (/classify)          (category,                  ║
║                            (/health)             subcategory,               ║
║                            (/stats)              confidence,                ║
║                                                  resolution_steps)          ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

---

## 🧠 Key Design Decisions

| Decision | Rationale |
|---|---|
| **Qdrant over FAISS** | Vectors persist to disk across restarts. No re-embedding on startup — cold start drops from ~5s to ~0.2s |
| **Ingestion separated from serving** | `ingest.py` runs once offline. App connects to existing vectors — KB updates don't require restarting the server |
| **Embedding cache (MD5 keyed)** | Repeated queries skip the OpenAI API call entirely. Implemented as an in-process dict — zero infrastructure overhead |
| **Min-max normalization before blend** | Raw semantic scores live in ~[0.45–0.72]; keyword scores in ~[0–0.30]. Without normalization, semantic dominates regardless of α. Normalization makes α a true control knob |
| **TF-IDF rebuilt at startup** | Deterministic and fast (~0.3s at 500 rows). Persistence adds complexity with no benefit at this scale |
| **`response_format=json_object` + `_validate_and_coerce()`** | JSON mode guarantees syntactic validity. Schema validation guarantees semantic correctness — two separate safety layers |
| **`temperature=0.2` for generation** | Classification must be deterministic — same complaint → same category every time. Low temperature prevents creative variation |
| **FastAPI lifespan context manager** | Retriever built once at server startup and shared across all requests — no per-request TF-IDF rebuild or Qdrant reconnection |

---

## 🛠 Tech Stack

<div align="center">

| Layer | Technology | Purpose |
|---|---|---|
| **Vector Store** | ![Qdrant](https://img.shields.io/badge/Qdrant-DC244C?style=flat-square&logo=qdrant&logoColor=white) Qdrant | Persistent semantic search |
| **Embeddings** | ![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=flat-square&logo=openai&logoColor=white) text-embedding-3-small | Dense vector generation |
| **LLM** | ![OpenAI](https://img.shields.io/badge/OpenAI-412991?style=flat-square&logo=openai&logoColor=white) GPT-4o-mini | Structured classification & resolution |
| **Keyword Search** | ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white) TF-IDF | Exact term matching |
| **REST API** | ![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white) FastAPI + Uvicorn | Production serving layer |
| **UI** | ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white) Streamlit | Interactive demo interface |
| **Evaluation** | ![RAGAS](https://img.shields.io/badge/RAGAS-00C853?style=flat-square) RAGAS | RAG quality measurement |
| **Container** | ![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white) Docker Compose | Qdrant orchestration |
| **KB Generation** | ![litellm](https://img.shields.io/badge/litellm-gray?style=flat-square) litellm | Provider-agnostic synthetic data |
| **Data** | ![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white) pandas + numpy | Data handling |

</div>

---

## 📁 Project Structure

```
hybrid-retrieval-rag/
│
├── 📄 docker-compose.yml        # Qdrant container definition
├── 📄 requirements.txt          # All Python dependencies
├── 📄 .env.example              # Environment variable template
├── 📄 .gitignore
│
├── 🚀 app.py                    # Streamlit UI — user-facing demo
├── 🚀 api.py                    # FastAPI REST API — production serving
├── ⚙️  ingest.py                # ONE-TIME: embed KB → upsert to Qdrant
├── 🧪 evaluate.py               # RAGAS evaluation (20 test queries)
├── 🔧 generate_kb.py            # Synthetic KB generation via litellm
│
├── 📂 data/
│   └── knowledge_base.csv       # 500+ support issue entries
│
└── 📂 src/
    ├── __init__.py
    ├── config.py                # Centralised settings from .env
    ├── retrieval.py             # HybridRetriever (Qdrant + TF-IDF + cache)
    └── llm.py                   # LLM response generator + schema validation
```

---

## ⚡ Quick Start

### Prerequisites

- Python 3.10+
- Docker Desktop (running)
- OpenAI API key

### 1. Clone the repository

```bash
git clone https://github.com/PrasadVichare-28/hybrid-retrieval-rag.git
cd hybrid-retrieval-rag
```

### 2. Create virtual environment

```bash
# Using uv (recommended)
uv venv .venv

# Windows
.venv\Scripts\activate.bat

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
uv pip install -r requirements.txt
```

### 4. Configure environment

```bash
# Windows
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

Open `.env` and set your `OPENAI_API_KEY`.

### 5. Start Qdrant

```bash
docker-compose up -d
```

Verify at: `http://localhost:6333/dashboard`

### 6. Generate the knowledge base

```bash
python generate_kb.py --count 500 --batch-size 10
```

### 7. Ingest into Qdrant *(run once)*

```bash
python ingest.py
```

> After this completes, vectors are persisted to disk. The app starts instantly on every subsequent run — no re-embedding.

### 8. Run the application

**Streamlit UI** (user-facing demo):
```bash
streamlit run app.py
# → http://localhost:8501
```

**FastAPI REST API** (production serving):
```bash
uvicorn api:app --reload
# → http://localhost:8000/docs  (Swagger UI)
```

### 9. Run RAGAS evaluation *(optional)*

```bash
python evaluate.py --output evaluation_results/run_01.json
```

---

## 📊 RAGAS Evaluation Results

Evaluated across **20 hand-crafted test queries** covering all 9 support categories.

```
┌─────────────────────┬────────┬──────────────────────────────────────────────┐
│ Metric              │ Score  │ What it measures                             │
├─────────────────────┼────────┼──────────────────────────────────────────────┤
│ context_precision   │ 0.9797 │ % of retrieved context that is relevant      │
│ answer_relevancy    │ 0.8783 │ % of answer relevant to the question         │
│ faithfulness        │ 0.4757 │ % of answer grounded in retrieved context    │
│ context_recall      │ 0.2167 │ % of needed context that was retrieved       │
└─────────────────────┴────────┴──────────────────────────────────────────────┘
```

**Interpretation:**
- **context_precision 0.98** — the hybrid retriever fetches the right KB entries with near-perfect precision
- **answer_relevancy 0.88** — GPT-4o-mini consistently produces on-topic resolution steps
- **faithfulness 0.48** — LLM expands short KB entries into detailed steps; RAGAS penalizes expansion beyond literal context
- **context_recall 0.22** — reflects a ground truth / KB content mismatch (ground truths are more specific than KB descriptions); addressable by enriching KB resolution detail

---

## 🌐 API Reference

### `POST /classify`

Classify a complaint and return structured resolution steps.

**Request:**
```json
{
  "complaint": "I paid via UPI but my order was not placed. Money got deducted.",
  "top_k": 5,
  "alpha": 0.6
}
```

**Response:**
```json
{
  "category": "Payment",
  "subcategory": "UPI Failure",
  "journey_stage": "Purchase",
  "confidence": "High",
  "summary": "UPI payment deducted but order not placed.",
  "resolution_steps": [
    "Check your UPI app for transaction status.",
    "Note the transaction reference ID.",
    "Wait 10 minutes — auto-reversal may be in progress.",
    "Contact your bank if amount not reversed within 24 hours.",
    "Raise a support ticket with the transaction ID."
  ],
  "retrieved_context": [...],
  "cache_stats": { "cached_queries": 1 }
}
```

### `GET /health`
Liveness + readiness check. Returns Qdrant connection status and vector count.

### `GET /stats`
Runtime statistics — KB size, cached embeddings, active models.

**Interactive docs:** `http://localhost:8000/docs`

---

## 📚 Knowledge Base

`data/knowledge_base.csv` contains **500+ synthetic support ticket templates** across **9 categories**:

| Category | Subcategories | Journey Stage |
|---|---|---|
| **Payment** | Failed Transaction, UPI Failure, Refund, OTP, Duplicate Charge, Net Banking, EMI, International | Purchase, Post-Purchase |
| **Account** | Login Failure, Account Locked, KYC, Profile Update, Password Reset, 2FA | Pre/During/Post-Purchase |
| **Order** | Not Placed, Wrong Item, Delayed, Cancellation, Return, Missing Item, Exchange | Purchase, Post-Purchase |
| **Delivery** | Agent Issue, Package Damaged, Wrong Address, Failed Attempt, Customs | Post-Purchase |
| **Technical** | App Crash, Slow Loading, Search Failure, Payment Gateway, Checkout Error | Pre-Purchase, Purchase |
| **Coupon** | Not Applied, Cashback Missing, Referral Bonus, Discount Mismatch | Purchase, Post-Purchase |
| **Subscription** | Not Activated, Auto-Renewal Dispute, Downgrade, Benefits Not Unlocked | Purchase, Post-Purchase |
| **Wallet** | Balance Not Updated, Payment Failed, Top-Up Failure, Withdrawal Issue | Purchase, Post-Purchase |
| **Fraud** | Unauthorized Transaction, Account Hacked, Phishing, Seller Fraud | Post-Purchase |

---

## 🔧 Extending the Project

```bash
# Add more KB entries and re-ingest
python generate_kb.py --count 200 --categories Payment Fraud
python ingest.py

# Change embedding model (requires full re-ingestion)
# 1. Update EMBEDDING_MODEL in .env
# 2. python ingest.py --recreate

# Change LLM
# Update LLM_MODEL in .env — no re-ingestion needed

# Run evaluation with different settings
python evaluate.py --top-k 3 --alpha 0.4 --output evaluation_results/run_02.json

# Generate KB using a different provider (Anthropic Claude)
python generate_kb.py --model claude-3-haiku-20240307 --count 100

# Generate KB using a local model (Ollama)
python generate_kb.py --model ollama/mistral --api-base http://localhost:11434 --count 50
```

**Roadmap ideas:**
- 🔄 Cross-encoder reranker between retrieval and generation
- 💾 Redis-backed persistent embedding cache
- 📈 LangSmith tracing for production observability  
- 🤖 LangGraph multi-agent escalation workflow
- 🐳 Full Dockerization with `Dockerfile` for `api.py`

---

## 🙏 Acknowledgements

> Originally inspired by [techwithprateek/hybrid-retrieval-rag](https://github.com/techwithprateek/hybrid-retrieval-rag).  
> Significantly extended with persistent vector store (Qdrant), embedding cache,  
> FastAPI production serving layer, RAGAS evaluation, and redesigned UI.

---

<div align="center">

**Built with** ❤️ **using Python · Qdrant · OpenAI · FastAPI · Streamlit · RAGAS**

[![LinkedIn](https://img.shields.io/badge/Connect_on_LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/YOUR_LINKEDIN)
[![Portfolio](https://img.shields.io/badge/Portfolio-000000?style=for-the-badge&logo=github&logoColor=white)](https://prasadvichare-28.github.io/)

</div>
