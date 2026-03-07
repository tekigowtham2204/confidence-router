<div align="center">

# 🔀 Confidence Router

### LLM Output Confidence Scoring & Routing Middleware

**Not all LLM outputs deserve the same level of trust. Route accordingly.**

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.31+-red.svg)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![LangChain](https://img.shields.io/badge/LangChain-Compatible-orange.svg)](#)

</div>

---

## 🧠 Why I Built This

> **I built guardrails for FinSense AI and CareNote AI. Every time, I needed the same thing: a way to route uncertain LLM outputs to human review. So I extracted the pattern into reusable middleware.**

Every production LLM system needs to answer one question before showing output to a user: **"How confident are we?"**

Without confidence scoring, your system treats a hallucinated medication name with the same authority as a well-grounded fact. That's not a bug — it's a design failure.

Confidence Router is a **drop-in middleware layer** that:
1. Intercepts any LLM output
2. Scores confidence using **entropy** and **self-consistency sampling**
3. Routes based on confidence: pass-through → human review → fallback model

Extracted from the guardrail architectures in [FinSense AI](https://linkedin.com/in/gowthambhaskar) and CareNote AI.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 📊 **Entropy Scoring** | Token-level entropy for measuring output uncertainty |
| 🔄 **Self-Consistency** | Sample N generations and measure agreement |
| 🔀 **Smart Routing** | High confidence → pass, Medium → review, Low → fallback |
| 🔌 **Drop-in Compatible** | Works with LangChain and raw OpenAI/Gemini calls |
| 📈 **Confidence Dashboard** | Visualize routing decisions in real-time |
| 🎮 **Demo Mode** | Full simulation without API keys |

---

## 🚀 Quick Start

```bash
git clone https://github.com/tekigowtham2204/confidence-router.git
cd confidence-router
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

---

## 🏗️ Architecture

```
              ┌─────────────┐
              │  LLM Output  │
              └──────┬──────┘
                     │
              ┌──────▼──────┐
              │  Confidence  │
              │  Scorer      │
              │  (Entropy +  │
              │  Consistency) │
              └──────┬──────┘
                     │
         ┌───────────┼───────────┐
         │           │           │
    ┌────▼────┐ ┌────▼────┐ ┌────▼────┐
    │ HIGH    │ │ MEDIUM  │ │ LOW     │
    │ ≥0.8   │ │ 0.5-0.8 │ │ <0.5    │
    │         │ │         │ │         │
    │ Pass-   │ │ Human   │ │ Fallback│
    │ through │ │ Review  │ │ Model   │
    └─────────┘ └─────────┘ └─────────┘
```

---

## 📁 Project Structure

```
confidence-router/
├── app.py                          # Streamlit dashboard
├── src/
│   ├── core/
│   │   ├── entropy_scorer.py      # Token-level entropy scoring
│   │   ├── consistency_sampler.py # Self-consistency across N generations
│   │   ├── router.py             # Confidence-based routing engine
│   │   └── middleware.py          # Drop-in middleware wrapper
│   └── llm/
│       └── base.py               # LLM abstraction
├── tests/
│   └── test_router.py            # Unit tests for routing logic
└── requirements.txt
```

---

## 👤 Author

**Gowtham Bhaskar Teki** — Aspiring GenAI Product Manager

- 🔗 [LinkedIn](https://linkedin.com/in/gowthambhaskar)
- 🐙 [GitHub](https://github.com/tekigowtham2204)

---

<div align="center">

*Extracted from the guardrail architecture in FinSense AI and CareNote AI.
Because a confident hallucination is more dangerous than an uncertain fact.*

</div>
