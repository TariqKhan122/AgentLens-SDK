# 🔭 AgentLens SDK — Three-Agent Ollama Pipeline

> **100% Local · No API Key · Three Specialized Agents · Powered by Ollama**

AgentLens SDK uses a **three-agent pipeline** — all running on your local Ollama models — to discover and rank the best LLMs for any agentic AI workflow.

---

## 🤖 Three-Agent Architecture

```
Your Workflow Description
         │
         ▼
┌─────────────────────┐
│   ① Analyst Agent   │  Understands workflow requirements
│   (Ollama)          │  Identifies needed capabilities
└────────┬────────────┘
         │ analysis brief
         ▼
┌─────────────────────┐
│   ② Research Agent  │  Recalls LLM knowledge
│   (Ollama)          │  Compares candidates by fitness
└────────┬────────────┘
         │ research summary
         ▼
┌─────────────────────┐
│   ③ Formatter Agent │  Converts to strict JSON
│   (Ollama)          │  Ranks by suitability score
└────────┬────────────┘
         │ structured JSON
         ▼
    Flask API → Beautiful UI
```

---

## ✨ Features

- 🤖 **Three-Agent Pipeline** — Analyst → Research → Formatter
- ⬡ **100% Local** — All agents run on your Ollama models
- 🔑 **No API Key** — No OpenAI, no Anthropic, no cost
- ☁ **Cloud + OSS Recommendations** — GPT-4o, Claude, Llama, Mistral, Qwen & more
- ⬡ **Local Model Inventory** — All installed Ollama models with suitability scores
- 🧪 **Live Model Testing** — Test any local model directly from the UI
- ⊞ **Comparison Table** — Side-by-side ranked comparison
- 🎨 **Custom Dark UI** — Beautiful Flask + HTML/CSS/JS, no Streamlit

---

## 🛠 Tech Stack

| Component | Technology |
|-----------|-----------|
| Agent Pipeline | 3 custom agents via Ollama REST API |
| AI Models | Any local Ollama model (llama3.2, mistral, qwen2.5…) |
| Backend | Python 3.10+ · Flask |
| Frontend | Vanilla HTML · CSS · JavaScript |
| HTTP Client | requests |

---

## 🚀 Setup

### 1. Make sure Ollama is running
```bash
ollama serve         # start Ollama (if not already running)
ollama pull llama3.2 # pull at least one model
```

### 2. Create virtual environment
```bash
uv venv
.venv\Scripts\activate    # Windows
source .venv/bin/activate  # Mac/Linux
```

### 3. Install dependencies
```bash
uv pip install -r requirements.txt
```

### 4. Run
```bash
python app.py
```
Open: **http://localhost:5000**

---

## 📁 Project Structure

```
AgentLens-SDK/
├── app.py              # Flask routes
├── agents.py           # Three agent definitions (Analyst, Research, Formatter)
├── pipeline.py         # Orchestrates agents + JSON parsing + local model scoring
├── ollama_client.py    # Low-level Ollama REST API wrapper
├── config.py           # Settings
├── requirements.txt    # Dependencies
├── README.md
└── templates/
    └── index.html      # Full frontend UI
```

---

## 🆚 Comparison with Other Versions

| Feature | Lens-Agentic (v1) | AgentLens-SDK (this) |
|---------|------------------|----------------------|
| Agents | 1 (single call) | 3 (pipeline) |
| Architecture | Simple prompt | Analyst→Research→Formatter |
| API Key | ❌ Not needed | ❌ Not needed |
| Backend | Ollama | Ollama |
| Cost | Free | Free |
| UI Trace | ❌ | ✅ Live agent trace |

---

## 🎓 Academic Info

**Institution:** Corvit Systems · **Program:** NAVTTC | Digital Pakistan  
**Track:** AI (ML, DL) Engineering · **Assessment:** Mid-Term Exam (50% Marks)
