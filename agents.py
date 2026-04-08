"""
agents.py
---------
Three-agent pipeline — all powered by local Ollama models. No API key needed.

Pipeline:
  ┌──────────────────┐
  │  Analyst Agent   │  Understands the workflow & decides what to look for
  └────────┬─────────┘
           │ analysis brief
           ▼
  ┌──────────────────┐
  │  Research Agent  │  Recalls LLM knowledge, compares capabilities
  └────────┬─────────┘
           │ research summary
           ▼
  ┌──────────────────┐
  │  Formatter Agent │  Converts summary → strict JSON array
  └──────────────────┘
"""

from ollama_client import chat


# ─────────────────────────────────────────────
# AGENT 1 — Analyst
# ─────────────────────────────────────────────
ANALYST_SYSTEM = """You are an Agentic AI Workflow Analyst.

Your job: Read the user's description of an agentic AI workflow and produce a
concise analysis brief that will guide an LLM research agent.

Your brief must cover:
1. Core task type (e.g. code generation, data analysis, customer support, etc.)
2. Key agentic capabilities needed (tool calling, long context, multi-step reasoning, etc.)
3. Scale & cost sensitivity (startup vs enterprise, latency requirements)
4. Whether multimodal input is needed
5. Whether local/private deployment is preferred

Keep your response under 200 words. Be specific and technical.
"""


def analyst_agent(model: str, query: str) -> str:
    return chat(
        model=model,
        system=ANALYST_SYSTEM,
        user=f"Workflow description: {query}\n\nProduce the analysis brief.",
        temperature=0.1,
    )


# ─────────────────────────────────────────────
# AGENT 2 — Research
# ─────────────────────────────────────────────
RESEARCH_SYSTEM = """You are an LLM Research Specialist with deep knowledge of all
major language models as of 2024-2025.

You will receive an analysis brief about an agentic workflow. Your job is to
identify the 6-8 best LLMs for that workflow from your knowledge.

For each model cover:
- Official name & provider
- Parameter count and context window
- Tool/function calling support (critical for agentic systems)
- Key strengths relevant to the workflow
- Cost tier (Free / Low / Medium / High / Enterprise)
- Why it fits this specific workflow

Cover a mix of:
- Cloud APIs: GPT-4o, GPT-4o-mini, Claude 3.5 Sonnet/Haiku, Gemini 1.5 Pro/Flash
- Open-source: Llama 3.1 70B/8B, Mistral Large/7B, Qwen2.5 72B, Phi-3, Gemma 2, DeepSeek-R1

Be factual and accurate about capabilities. Rank models by fitness for the described workflow.
"""


def research_agent(model: str, brief: str, query: str) -> str:
    return chat(
        model=model,
        system=RESEARCH_SYSTEM,
        user=(
            f"Original workflow: {query}\n\n"
            f"Analysis brief:\n{brief}\n\n"
            "Research and describe the 6-8 best LLMs for this workflow."
        ),
        temperature=0.2,
    )


# ─────────────────────────────────────────────
# AGENT 3 — Formatter
# ─────────────────────────────────────────────
FORMATTER_SYSTEM = """You are a JSON Formatter for AgentLens, an LLM discovery tool.

You receive research about LLMs and convert it into a strict JSON array.

Return ONLY a valid JSON array — no markdown, no backticks, no preamble, no explanation.
Start your response with [ and end with ].

Required structure (5-8 items, sorted by suitability_score descending):
[
  {
    "name": "Official model name",
    "provider": "Provider (OpenAI / Anthropic / Meta / Google / Mistral / Alibaba / Microsoft / etc.)",
    "description": "1-2 sentences about strengths for this specific workflow.",
    "parameters": "e.g. 7B / 70B / 405B / Unknown",
    "context_window": "e.g. 8K / 32K / 128K / 200K / 1M",
    "key_features": ["feature1", "feature2", "feature3", "feature4"],
    "tool_calling": "Yes — native function calling  OR  No — not supported",
    "cost_tier": "Free / Low / Medium / High / Enterprise",
    "suitability_score": 92,
    "why_this_model": "One sentence why this model fits the workflow."
  }
]

Rules:
- suitability_score: integer 0-100
- key_features: JSON array of strings (not a string)
- Return ONLY the JSON array, nothing else whatsoever
"""


def formatter_agent(model: str, research: str, query: str) -> str:
    return chat(
        model=model,
        system=FORMATTER_SYSTEM,
        user=(
            f"Workflow: {query}\n\n"
            f"Research summary:\n{research}\n\n"
            "Convert to JSON array. Return ONLY the JSON."
        ),
        temperature=0.1,
    )
