# Employee Knowledge Assistant (Advanced RAG)

A production-style **Retrieval-Augmented Generation (RAG)** assistant that answers employee questions
from a fictional company's documents (leave, travel, benefits, IT and conduct policies). It goes beyond
"chat with a PDF": **hybrid search (vector + BM25)**, **cross-encoder reranking**, **conversation memory**,
**source citations**, **hallucination guarding**, a **Streamlit** UI, and **Claude** as the main LLM with
a **local Ollama model as an automatic fallback**.

> IIT Patna × USDC GenAI Development Program – Final Evaluation, **Project 2**.
> **Wholly created by Shyam Dafale** as a capstone project.
> "Nimbus Technologies" and all its policies are fictional.

---

## ▶️ View the Project

- **Live localhost demo:** [`Employee_Knowledge_Assistant_Live_Demo.mp4`](Employee_Knowledge_Assistant_Live_Demo.mp4)
- **Project presentation:** [`Employee_Knowledge_Assistant_Presentation.pptx`](Employee_Knowledge_Assistant_Presentation.pptx)

### Demo

[![Watch the actual live localhost demo](https://img.shields.io/badge/Watch-Actual%20Localhost%20Demo-69C9FF?style=for-the-badge)](Employee_Knowledge_Assistant_Live_Demo.mp4)

## ⚡ Quick start: one file, everything automatic

| OS | What to do |
|---|---|
| **Windows** | Extract the project (for example to `C:\Software\employee-knowledge-assistant`) and **double-click `run.bat`** |
| **macOS / Linux** | In a terminal, in the project folder: `./run.sh` |

The first run takes 10–20 minutes, mostly downloads, and does everything for you:
1. Installs **Python 3.12** if no suitable Python exists (Windows, via winget).
2. Creates the virtual environment `.venv`. If the folder was copied from another computer with a `.venv` inside, it is recreated automatically.
3. Installs all Python packages. This is repeated only when `requirements.txt` changes.
4. Creates `.env` and asks **once** for an optional Claude API key. Press Enter to skip and run fully locally with Ollama.
5. Installs **Ollama** if missing (Windows via winget, macOS via Homebrew), starts it, and downloads the model.
   On computers with less than 12 GB of RAM it picks the smaller `llama3.2:3b`.
6. Builds the document index. This is repeated only when files in `data/documents` change.
7. Starts the app and **opens it in your browser**. If port 8501 is busy, it uses the next free port.

Later runs start in a few seconds. Close the window, or press `Ctrl+C`, to stop the app.

Launcher options (for example `run.bat --reindex`): `--reindex` (rebuild the index), `--reinstall` (recreate `.venv`),
`--skip-ollama` (Claude only), `--no-browser`, `--port 8600`.

The step-by-step manual commands below do the same thing by hand.

---

## Table of contents
1. [Problem statement](#1-problem-statement)
2. [Solution overview](#2-solution-overview)
3. [Architecture](#3-architecture)
4. [Technology stack](#4-technology-stack)
5. [Project structure](#5-project-structure)
6. [Run it on Windows, step by step](#6-run-it-on-windows-step-by-step)
7. [macOS / Linux commands](#7-macos--linux-commands)
8. [Environment variables](#8-environment-variables)
9. [Sample inputs and outputs](#9-sample-inputs-and-outputs)
10. [Running the tests](#10-running-the-tests)
11. [Key design decisions](#11-key-design-decisions)
12. [Limitations](#12-limitations)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. Problem statement
Employees waste time searching long policy documents or waiting for HR to answer routine questions
("How many leave days can I carry forward?", "What is the hotel limit in Mumbai?"). A basic chatbot
can't be trusted because it may invent policy details. We need an assistant that:
- answers **only from company documents**, with **citations**,
- understands **follow-up questions**,
- says clearly when the answer **is not in the documents**,
- runs **locally**, with no paid infrastructure required.

## 2. Solution overview
| Requirement | How it is implemented | Where |
|---|---|---|
| Document ingestion (≥2 formats) | PDF, DOCX (incl. tables), TXT, MD loaders; batch load; bad files reported, not fatal | `src/loaders.py` |
| Chunking | Recursive splitter (paragraph → line → sentence), 800 chars, 120 overlap, stable chunk IDs | `src/chunking.py` |
| Embeddings | Local `sentence-transformers/all-MiniLM-L6-v2` (or Ollama `nomic-embed-text`) | `src/embeddings.py` |
| Vector DB | **ChromaDB**, persisted to `vector_db/` | `src/vectorstore.py` |
| Basic retrieval | Semantic similarity search (cosine) | `src/retrieval.py` |
| **Hybrid search** | Vector search + **BM25** keyword search, merged with **Reciprocal Rank Fusion** | `src/retrieval.py` |
| **Reranking** | Cross-encoder `ms-marco-MiniLM-L-6-v2` rescores the candidates, keeps the top 4 | `src/reranker.py` |
| **Conversation memory** | Sliding window of the last 6 exchanges; follow-ups are rewritten into standalone questions | `src/memory.py`, `src/rag_pipeline.py` |
| **Source citations** | Answers cite `[n]`; the UI lists the files/pages actually cited, with excerpts | `src/rag_pipeline.py`, `app.py` |
| **Streamlit UI** | Chat, history, clear/reset, sources, retrieval-details panel, rebuild index, error messages | `app.py` |
| **Hallucination handling** | (1) relevance gate: if nothing relevant is retrieved → "not found" *without calling the LLM*; (2) strict grounded prompt with an exact "not found" reply | `src/rag_pipeline.py`, `src/prompts.py` |
| LLM | **Claude** (official Anthropic SDK) → falls back to local **Ollama** automatically | `src/llm.py` |
| Engineering | `.env` config, logging to `logs/app.log`, unit tests, no secrets in git | `src/config.py`, `src/logger.py`, `tests/` |

## 3. Architecture

```mermaid
flowchart TD
    subgraph Ingestion ["Ingestion  (python ingest.py)"]
        A[data/documents<br/>PDF · DOCX · TXT · MD] --> B[Document loaders]
        B --> C[Chunking<br/>800 chars / 120 overlap]
        C --> D[Embeddings<br/>sentence-transformers]
        D --> E[(ChromaDB<br/>vector_db/)]
    end

    subgraph Query ["Question answering  (streamlit run app.py)"]
        Q[User question] --> M{History?}
        M -- yes --> R[Condense follow-up into<br/>standalone question - LLM]
        M -- no --> H
        R --> H
        H[Hybrid search] --> V[Vector search<br/>top 10]
        H --> K[BM25 keyword search<br/>top 10]
        V --> F[Reciprocal Rank Fusion]
        K --> F
        F --> RR[Cross-encoder reranking<br/>keep top 4]
        RR --> G{Relevant?<br/>score ≥ threshold}
        G -- no --> NF[“Not found in documents”]
        G -- yes --> L[LLM + memory<br/>grounded prompt with numbered excerpts]
        L --> ANS[Answer with citations + sources]
        NF --> UI[Streamlit UI]
        ANS --> UI
    end

    E -. chunks .-> V
    E -. chunks for BM25 .-> K

    subgraph LLM ["LLM with fallback"]
        C1[Claude - Anthropic API] -- unavailable --> O1[Ollama - local model]
    end
    L --- LLM
```

Plain-text version:
```
Documents → Loader → Chunking → Embeddings → ChromaDB
                                                │
Query ─(memory: rewrite follow-up)─┬─ Vector search ─┐
                                   └─ BM25 search ───┴→ RRF fusion → Reranker → relevance gate
                                                                                 │
                                         Claude (→ Ollama fallback) + memory ←───┘
                                                       │
                                     Grounded answer + [n] citations + sources → Streamlit UI
```

## 4. Technology stack
| Layer | Technology |
|---|---|
| Language | Python 3.11 / 3.12 (3.10–3.13 work) |
| LLM (primary) | Claude via the official `anthropic` SDK (default `claude-opus-5-5`) |
| LLM (fallback / offline) | Ollama (`llama3.1:8b` by default) via `langchain-ollama` |
| RAG framework | LangChain (`langchain-core`, `langchain-text-splitters`, `langchain-chroma`, `langchain-huggingface`) |
| Vector DB | ChromaDB (local, persistent) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local, free) |
| Keyword search | `rank-bm25` (BM25Okapi) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` (local, free) |
| Parsing | `pypdf`, `python-docx` |
| UI | Streamlit |
| Config / logs / tests | python-dotenv, logging (rotating file), pytest |

## 5. Project structure
```
employee-knowledge-assistant/
├── run.bat / run.sh / run.py # one-click launcher (setup + start)
├── app.py                    # Streamlit chat UI
├── ingest.py                 # CLI: build/rebuild the vector index
├── ask.py                    # CLI: chat in the terminal / generate sample outputs
├── sample_questions.txt      # sample input questions (one conversation)
├── requirements.txt          # runtime dependencies
├── requirements-dev.txt      # + pytest, reportlab (tests, sample-doc generator)
├── .env.example              # configuration template (copy to .env)
├── .gitignore                # keeps .env, vector_db/, logs/ out of git
├── data/
│   └── documents/            # sample company documents (3 PDF, 2 DOCX, 1 MD, 1 TXT)
├── sample_outputs/           # transcripts produced by ask.py
├── scripts/
│   └── create_sample_docs.py # regenerates the sample documents
├── src/
│   ├── config.py             # all settings from .env (no hard-coded values)
│   ├── logger.py             # console + rotating file logging
│   ├── loaders.py            # PDF / DOCX / TXT / MD loaders with error handling
│   ├── chunking.py           # chunking with stable chunk IDs
│   ├── embeddings.py         # embedding model factory
│   ├── vectorstore.py        # ChromaDB build / load
│   ├── ingestion.py          # load → chunk → embed → store
│   ├── retrieval.py          # vector + BM25 hybrid search with RRF
│   ├── reranker.py           # cross-encoder reranking
│   ├── memory.py             # conversation memory (sliding window)
│   ├── prompts.py            # prompt templates
│   ├── llm.py                # Claude, Ollama and the fallback chain
│   └── rag_pipeline.py       # orchestrates the whole RAG flow
└── tests/                    # offline unit tests (fake LLM/embeddings)
```
Created at runtime (git-ignored): `.venv/`, `.env`, `vector_db/`, `logs/`, `.setup_state.json`.

---

## 6. Run it on Windows, step by step

Run every command in **PowerShell**, one at a time. The project goes in
`C:\Software\employee-knowledge-assistant`.

### Step 1: Install the prerequisites (one-time)
1. **Python 3.12**: https://www.python.org/downloads/. During setup, tick **"Add python.exe to PATH"**.
2. **Ollama** (the local LLM fallback): https://ollama.com/download. Install it; it then runs in the background.
3. (Optional) **Git**: https://git-scm.com/download/win, needed only to push the project to GitHub.

Check that Python is installed:
```powershell
python --version
```

### Step 2: Put the project in `C:\Software`
Extract the zip so that the folder `C:\Software\employee-knowledge-assistant` contains `app.py`. Then:
```powershell
cd C:\Software\employee-knowledge-assistant
```

### Step 3: Create a virtual environment
```powershell
python -m venv .venv
```

### Step 4: Activate the virtual environment
```powershell
.\.venv\Scripts\Activate.ps1
```
Your prompt should now start with `(.venv)`.
If PowerShell says *"running scripts is disabled on this system"*, run this once, then activate again:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```
(With **Command Prompt** instead of PowerShell, activate with `.venv\Scripts\activate.bat`.)

### Step 5: Upgrade pip
```powershell
python -m pip install --upgrade pip
```

### Step 6: Install the dependencies
This takes a few minutes the first time because it downloads PyTorch for the embedding and reranker models.
```powershell
pip install -r requirements.txt
```

### Step 7: Create your `.env` file
```powershell
Copy-Item .env.example .env
```

### Step 8: Add your Claude credentials
Open the file:
```powershell
notepad .env
```
Set your key on this line, then save and close:
```
ANTHROPIC_API_KEY=sk-ant-...your key...
```
Alternatively, if you have the Anthropic `ant` CLI, run `ant auth login` once and leave `ANTHROPIC_API_KEY` empty.
**With no key at all, the app still works using Ollama only** (or set `LLM_PROVIDER=ollama`).

### Step 9: Download the local fallback model (one-time, about 4.7 GB)
```powershell
ollama pull llama3.1:8b
```
On a laptop with 8 GB of RAM or less, use a smaller model: `ollama pull llama3.2:3b`, and set
`OLLAMA_MODEL=llama3.2:3b` in `.env`.

Check that Ollama is running and the model is listed:
```powershell
ollama list
```

### Step 10: Build the document index
The first run downloads the embedding model (~90 MB) from Hugging Face.
```powershell
python ingest.py
```
Expected output:
```
=== Ingestion complete ===
Files indexed : 7
   - Benefits_Guide.docx
   - Code_of_Conduct.pdf
   ...
Chunks        : 23
```

### Step 11: Start the app
```powershell
streamlit run app.py
```
Your browser opens at **http://localhost:8501**. Ask a question, or click one of the example buttons.
To stop the app, press `Ctrl + C` in PowerShell.

### Step 12 (optional): Chat in the terminal and save a sample output
```powershell
python ask.py --questions-file sample_questions.txt --output sample_outputs/sample_conversation.md
```
Interactive terminal chat:
```powershell
python ask.py
```

### Next time
Only these commands are needed:
```powershell
cd C:\Software\employee-knowledge-assistant
```
```powershell
.\.venv\Scripts\Activate.ps1
```
```powershell
streamlit run app.py
```

### Adding your own documents
Copy `.pdf`, `.docx`, `.txt` or `.md` files into `data\documents\`, then either run `python ingest.py` again
or click **🔄 Rebuild index** in the app's sidebar.

---

## 7. macOS / Linux commands
```bash
cd employee-knowledge-assistant
```
```bash
python3 -m venv .venv
```
```bash
source .venv/bin/activate
```
```bash
pip install -r requirements.txt
```
```bash
cp .env.example .env
```
```bash
ollama pull llama3.1:8b
```
```bash
python ingest.py
```
```bash
streamlit run app.py
```

---

## 8. Environment variables
All settings live in `.env` (template: `.env.example`). The most important ones:

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `auto` | `auto` = Claude, then Ollama if Claude fails · `anthropic` = Claude only · `ollama` = local only |
| `ANTHROPIC_API_KEY` | *(empty)* | Claude API key (or use `ant auth login`). **Never commit it.** |
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | Claude model. `claude-sonnet-5-5` or `claude-haiku-5-5` are cheaper. |
| `ANTHROPIC_EFFORT` | `medium` | `low` / `medium` / `high`: depth of reasoning vs. speed and cost |
| `ANTHROPIC_SERVER_FALLBACK` | `true` | If Claude declines a request, the API retries it on a fallback Claude model |
| `OLLAMA_MODEL` | `llama3.1:8b` | Local model used as the fallback |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server address |
| `EMBEDDING_PROVIDER` | `huggingface` | `huggingface` (sentence-transformers) or `ollama` |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder reranker |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `800` / `120` | Chunking, in characters |
| `VECTOR_TOP_K` / `BM25_TOP_K` | `10` / `10` | Candidates taken from each retriever |
| `RERANK_TOP_N` | `4` | Chunks passed to the LLM |
| `RERANK_MIN_SCORE` | `0.05` | Relevance gate; below it the app answers "not found" |
| `MEMORY_TURNS` | `6` | Exchanges remembered |
| `LOG_LEVEL` / `LOG_FILE` | `INFO` / `logs/app.log` | Logging |

If you change the embedding settings or the chunk settings, run `python ingest.py` again.

## 9. Sample inputs and outputs
- **Sample documents** (`data/documents/`): `Leave_Policy.pdf`, `Travel_Policy.pdf`, `Code_of_Conduct.pdf`,
  `Employee_Handbook.docx`, `Benefits_Guide.docx` (includes a table), `IT_Security_Policy.md`, `Company_FAQ.txt`.
- **Sample questions** (`sample_questions.txt`): one conversation that tests memory and the "not found" path:
  1. *How many days of annual leave do I get?* → 24 days, cites `Leave_Policy.pdf`
  2. *What about carry-forward?* → understood as the annual-leave carry-forward rule (10 days, use by 30 Sep)
  3. *How do I reset my VPN password?* → self-service portal steps, cites `IT_Security_Policy.md`
  4. *What is the hotel limit when I travel to Mumbai?* → INR 9,000/night, cites `Travel_Policy.pdf`
  5. *Can I accept a gift from a vendor?* → below INR 2,000 and not cash, cites `Code_of_Conduct.pdf`
  6. *What is the company's policy on cryptocurrency trading bonuses?* → **"I couldn't find this information…"**
- **Sample output**: generate a real transcript with your own LLM using
  `python ask.py --questions-file sample_questions.txt --output sample_outputs/sample_conversation.md`,
  and add screenshots of the UI to `sample_outputs/` for your submission.

Expected answer format:
```
Full-time employees get 24 working days of paid annual leave per leave year, accruing at 2 days
per completed month [1].

Sources:
- Leave_Policy.pdf, page 1
[answered by Claude (claude-opus-5-5)]
```

## 10. Running the tests
The tests run offline. They use fake embeddings, a fake LLM and a fake reranker, so they need no API key and no Ollama.
```powershell
pip install -r requirements-dev.txt
```
```powershell
python -m pytest -v
```
They cover the loaders (all formats, broken or unsupported files), chunk IDs, BM25, RRF fusion, hybrid search,
the "not found" gate, citations, memory and follow-up rewriting, and the Claude → Ollama fallback logic.

## 11. Key design decisions
1. **Claude first, local Ollama as fallback.** Claude gives the best answer quality. If it can't be used
   (no key, offline, rate limit, outage), the *same* request goes to Ollama, so the app works fully offline.
   The switch happens only *before* any text is produced, so two models' answers are never mixed.
   Invalid credentials disable Claude for the rest of the session, so there are no repeated slow failures.
   The UI shows which model answered.
2. **Hybrid search with Reciprocal Rank Fusion.** Embeddings catch paraphrases ("time off" ≈ "annual leave");
   BM25 catches exact terms (VPN, MFA, INR, policy names). Their scores aren't comparable, so RRF merges them
   by rank: `score = Σ 1/(60 + rank)`.
3. **Cross-encoder reranking.** It reads query and chunk *together*, which is more precise than embeddings.
   It runs only on about 15 candidates, so it stays fast on a CPU.
4. **Two-layer hallucination defence.** (a) A *relevance gate*: if the best reranked chunk scores below
   `RERANK_MIN_SCORE`, the app answers "not found" without calling the LLM, which is cheap and impossible to
   hallucinate. (b) A strict prompt: answer only from numbered excerpts, cite them, and reply with an exact
   "not found" sentence otherwise.
5. **Memory through question rewriting.** A follow-up ("What about carry-forward?") is rewritten into a
   standalone question *before retrieval*. Otherwise the search would look for "carry-forward" without knowing
   it refers to leave. The answer step also receives the recent history.
6. **Citations that match the answer.** Excerpts are numbered `[1]…[n]`. The sources shown are the ones the
   answer actually cited, with file name and PDF page.
7. **Everything local except the optional Claude call.** Embeddings, reranker, vector DB and fallback LLM all
   run on the laptop for free.
8. **Robust ingestion.** A corrupt or unsupported file is logged and reported; it doesn't stop the batch.
   Re-ingestion rebuilds the index, so deleted documents don't linger.
9. **No hard-coded values.** Every model name, path and threshold comes from `.env` through `src/config.py`.

## 12. Limitations
- Scanned PDFs (images without a text layer) are not OCR'd; they are reported as "no extractable text".
- The BM25 index is kept in memory and rebuilt at start-up. That is fine for hundreds of documents; a very large
  corpus would need a persistent keyword index (for example Elasticsearch or OpenSearch).
- Conversation memory lasts for the browser session only (not persisted, not multi-user).
- The relevance threshold is a heuristic; very unusual phrasing can occasionally be judged "not found".
- Local 3B–8B models follow citation instructions less reliably than Claude.
- The first run needs internet access to download the embedding and reranker models (~180 MB). After that it can run offline with Ollama.

## 13. Troubleshooting
| Problem | Fix |
|---|---|
| `No index found … Run python ingest.py` | Run `python ingest.py`, or click **Build the index now** in the app |
| `No Claude credentials found` in the log | Set `ANTHROPIC_API_KEY` in `.env` (or `ant auth login`). The app keeps working with Ollama. |
| `Ollama failed … Connection refused` | Start the Ollama app (or run `ollama serve`) and check `ollama list` |
| `model "llama3.1:8b" not found` | `ollama pull llama3.1:8b` |
| Embedding/reranker download fails (corporate proxy) | Set `HTTPS_PROXY` before running, or use Ollama embeddings: `ollama pull nomic-embed-text`, set `EMBEDDING_PROVIDER=ollama`, re-run `python ingest.py` |
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` |
| `pip install` fails building a package | Use Python 3.11 or 3.12 64-bit, and upgrade pip first |
| Answers are slow with Ollama | Use a smaller model (`llama3.2:3b`), or Claude |
| Logs | See `logs\app.log` |

---

## 🎬 Application Demo Video

The repository contains the actual live browser recording: `Employee_Knowledge_Assistant_Live_Demo.mp4`.

## 🎓 Capstone Project Author

This application was wholly created by **Shyam Dafale** as a capstone project for the **IIT Patna × USDC GenAI Development Program**.

Through its implementation, Shyam Dafale worked with and understood the concepts behind document ingestion, text chunking, embeddings, vector databases, hybrid retrieval, cross-encoder reranking, conversational memory, grounded answer generation, source citations, and hallucination prevention.

> **Student/Developer:** Shyam Dafale  
> **Program:** IIT Patna × USDC GenAI Development Program  
> **Project:** Employee Knowledge Assistant (Advanced RAG)

### Pushing to GitHub (submission)
`.gitignore` already excludes `.env`, `vector_db/` and `logs/`, so your API key is never committed.
```powershell
git init
```
```powershell
git add .
```
```powershell
git commit -m "Employee Knowledge Assistant - advanced RAG"
```
```powershell
git branch -M main
```
```powershell
git remote add origin https://github.com/<your-username>/employee-knowledge-assistant.git
```
```powershell
git push -u origin main
```
