# AegisLedger — LLM-Powered Fintech Risk, Fraud Ring & Underwriting Platform
> **Live App:** https://aegisledger-eight.vercel.app/  
> **Backend API Health:** https://aegisledger-api.onrender.com/health  
> *(Hosted on Render's $0 free tier—if the backend has been idle for 15 minutes, the first load takes ~45 seconds while the engine wakes up.)*

AegisLedger is an end-to-end, zero-cost-cloud fintech risk and underwriting workbench combining **SQL velocity telemetry**, **2-hop NetworkX identity graphs**, a **PyTorch Tabular MLP (`safetensors`) + LightGBM** risk engine, **Neon PostgreSQL `pgvector` Hybrid RAG**, **MCP-style risk tools**, a **LangGraph multi-agent adjudicator**, a **Human-in-the-Loop (HITL) escalation queue**, and a **50-scenario evaluation & guardrail benchmark**.

## Architecture

```text
React + TypeScript + Tailwind (Vercel)
        │  REST JSON
        ▼
FastAPI Backend (Render 512 MB Free Tier)
  ├── Quantitative Engine: SQL 72h Velocity + 2-Hop NetworkX Identity Graph + PyTorch MLP (NumPy export)
  ├── Hybrid RAG Engine:   Neon PostgreSQL + pgvector cosine similarity + lexical overlap
  ├── Agentic Workflow:    LangGraph (quant_agent -> policy_agent -> adjudicator_agent -> hitl_router)
  │     ├── MCP Tools:     score_entity_risk, inspect_identity_graph, retrieve_fintech_policies
  │     └── LLM Providers: Gemini 3.5 Flash-Lite / Groq Llama 3.3 / Deterministic Policy Fallback
  └── Eval & HF Registry:  50-scenario benchmark + safetensors model + Hugging Face Hub datasets
```

## Key Engineering Highlights
- **Zero-Drift 2-Hop Fraud Ring Detection:** Traverses only identity edges (`USES_DEVICE`, `USES_IP`, `LINKED_BANK`) to catch unflagged mule accounts (`USR-0183`) and collusive shell merchants (`MRC-037`) without false positives on innocent shoppers.
- **Memory-Constrained ML & RAG Design:** Trains PyTorch MLP + LightGBM offline, exports weights to Hugging Face **`safetensors`** (`< 1e-6` round-trip parity) and lightweight JSON for sub-millisecond NumPy inference, and benchmarks `sentence-transformers/all-MiniLM-L6-v2` against our 256-dim Neon `pgvector` Hybrid RAG retriever on Recall@3, MRR, latency, and process RSS (MB).
- **Grounded Multi-Agent Adjudication + HITL:** Every freeze, reserve, or approval cites retrieved `[POL-...]` clauses, enforces fail-closed safety clamps against prompt injection, and persists escalations in Neon's `risk_cases` queue for analyst sign-off.

## Hugging Face Hub Artifacts
- **Model (`safetensors` + Model Card):** `https://huggingface.co/SathyaKumarX/aegisledger-fraud-mlp`
- **50-Scenario Eval Dataset:** `https://huggingface.co/datasets/SathyaKumarX/aegisledger-risk-eval`

## Local Setup (Windows / VS Code)

### Backend
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Copy backend/.env.example -> backend/.env and add your Neon DATABASE_URL
python -m app.ml.seed_data --reset
python -m app.rag.retriever --seed
uvicorn app.main:app --reload --port 8000
```

### Frontend
```powershell
cd frontend
npm install
# Copy frontend/.env.example -> frontend/.env
npm run dev
```

### Tests & Offline Benchmarks
```powershell
cd backend
.\.venv\Scripts\Activate.ps1
python -m pytest -v                        # 15 automated API, Graph, RAG, Agent, HITL & Eval tests
python -m app.evals.run_eval               # 50-scenario golden & adversarial benchmark
python -m app.evals.benchmark_hf_rag       # HF sentence-transformers vs Neon pgvector RAM/Recall study
```