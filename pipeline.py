"""
pipeline.py
-----------
Orchestrates the three-agent pipeline and handles JSON parsing.
Also manages local model metadata for the UI.
"""

import json
import re
from ollama_client import best_model, list_models, is_running, generate
from agents import analyst_agent, research_agent, formatter_agent

TOOL_CALLING_MODELS = [
    "llama3", "llama3.1", "llama3.2", "llama3.3",
    "mistral", "mistral-nemo", "qwen2", "qwen2.5",
    "phi3", "phi3.5", "phi4", "gemma2", "gemma3",
    "deepseek-r1", "command-r", "mixtral", "functionary",
]


# ── Main pipeline ──────────────────────────────────────────────────────────────

def run_pipeline(query: str, model_override: str = None) -> dict:
    """
    Run all three agents and return structured results.
    Returns: { cloud_models, local_models, powered_by, trace }
    """
    if not is_running():
        raise RuntimeError("Ollama is not running. Please start it with: ollama serve")

    model = model_override or best_model()
    if not model:
        raise RuntimeError("No Ollama models installed. Run: ollama pull llama3.2")

    trace = []

    # Stage 1 — Analyst
    trace.append({"step": "Analyst Agent", "status": "running"})
    brief = analyst_agent(model, query)
    trace[-1]["status"] = "done"

    # Stage 2 — Research
    trace.append({"step": "Research Agent", "status": "running"})
    research = research_agent(model, brief, query)
    trace[-1]["status"] = "done"

    # Stage 3 — Formatter
    trace.append({"step": "Formatter Agent", "status": "running"})
    raw_json = formatter_agent(model, research, query)
    trace[-1]["status"] = "done"

    cloud_models = parse_json(raw_json)
    local_models  = get_local_models_scored(query)

    return {
        "cloud_models":  cloud_models,
        "local_models":  local_models,
        "powered_by":    model,
        "trace":         trace,
    }


# ── JSON parsing ───────────────────────────────────────────────────────────────

def parse_json(raw: str) -> list[dict]:
    if not raw:
        return fallback_models()

    cleaned = re.sub(r"```(?:json)?", "", raw).strip().rstrip("`").strip()

    try:
        data = json.loads(cleaned)
        if isinstance(data, list):
            return validate(data)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\[.*\]", cleaned, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group())
            if isinstance(data, list):
                return validate(data)
        except json.JSONDecodeError:
            pass

    return fallback_models()


def validate(models: list) -> list[dict]:
    required = ["name", "provider", "description", "parameters",
                "key_features", "tool_calling", "suitability_score"]
    valid = []
    for m in models:
        if not isinstance(m, dict):
            continue
        for k in required:
            if k not in m:
                m[k] = "Unknown" if k != "suitability_score" else 50
        if not isinstance(m.get("key_features"), list):
            m["key_features"] = [str(m["key_features"])]
        m.setdefault("cost_tier", "Unknown")
        m.setdefault("context_window", "Unknown")
        m.setdefault("why_this_model", "")
        try:
            m["suitability_score"] = int(m["suitability_score"])
        except (ValueError, TypeError):
            m["suitability_score"] = 50
        valid.append(m)
    return sorted(valid, key=lambda x: x.get("suitability_score", 0), reverse=True)


# ── Local models ───────────────────────────────────────────────────────────────

def get_local_models_scored(query: str) -> list[dict]:
    models = list_models()
    for m in models:
        m["tool_calling"] = any(k in m["name"].lower() for k in TOOL_CALLING_MODELS)
        m["suitability"]  = _score(m, query)
        m["cost"]         = "Free (Local)"
        m["privacy"]      = "Full Privacy"
    return models


def _score(m: dict, query: str) -> str:
    q, n = query.lower(), m["name"].lower()
    s = 3 if m.get("tool_calling") else 0
    for kw in ["instruct", "chat", "agent", "coder", "tool"]:
        if kw in n: s += 1
    if ("code" in q or "coding" in q) and ("code" in n or "deep" in n): s += 2
    if ("fast" in q or "light" in q) and m.get("size_gb", 99) < 5: s += 2
    return "Excellent" if s >= 5 else "Good" if s >= 3 else "Fair" if s >= 1 else "Limited"


def test_model(model_name: str, prompt: str) -> str:
    return generate(model_name, prompt)


# ── Fallback ───────────────────────────────────────────────────────────────────

def fallback_models() -> list[dict]:
    return [
        {
            "name": "GPT-4o", "provider": "OpenAI",
            "description": "OpenAI's flagship model with best-in-class tool use and reasoning for production agentic pipelines.",
            "parameters": "Unknown", "context_window": "128K",
            "key_features": ["Native function calling", "Parallel tool execution", "Multimodal", "Structured outputs"],
            "tool_calling": "Yes — native parallel function calling",
            "cost_tier": "High", "suitability_score": 96,
            "why_this_model": "Industry gold standard for reliable agentic tool use.",
        },
        {
            "name": "Claude 3.5 Sonnet", "provider": "Anthropic",
            "description": "Anthropic's top model with 200K context and exceptional multi-step reasoning for complex agent loops.",
            "parameters": "Unknown", "context_window": "200K",
            "key_features": ["Tool use API", "200K context", "Low hallucination", "Strong instruction following"],
            "tool_calling": "Yes — native tool use",
            "cost_tier": "High", "suitability_score": 94,
            "why_this_model": "Best-in-class for long-context, multi-step agentic workflows.",
        },
        {
            "name": "Llama 3.1 70B", "provider": "Meta",
            "description": "Meta's open-source flagship — strong tool calling, deployable locally via Ollama at zero cost.",
            "parameters": "70B", "context_window": "128K",
            "key_features": ["Open source", "Tool calling", "128K context", "Free to run locally"],
            "tool_calling": "Yes — function calling supported",
            "cost_tier": "Free", "suitability_score": 88,
            "why_this_model": "Best open-source option for self-hosted agentic systems.",
        },
        {
            "name": "Gemini 1.5 Pro", "provider": "Google",
            "description": "Google's multimodal model with 1M token context — ideal for agents processing massive documents.",
            "parameters": "Unknown", "context_window": "1M",
            "key_features": ["1M context", "Multimodal", "Function calling", "Google Search grounding"],
            "tool_calling": "Yes — native function calling",
            "cost_tier": "Medium", "suitability_score": 85,
            "why_this_model": "Unmatched context window for document-heavy workflows.",
        },
        {
            "name": "Mistral Large 2", "provider": "Mistral AI",
            "description": "Mistral's flagship with strong multilingual support, parallel tool calling, and cost efficiency.",
            "parameters": "123B", "context_window": "128K",
            "key_features": ["Parallel tool calling", "Multilingual", "128K context", "JSON mode"],
            "tool_calling": "Yes — native parallel function calling",
            "cost_tier": "Medium", "suitability_score": 82,
            "why_this_model": "Great cost-to-performance ratio for production agent deployments.",
        },
        {
            "name": "Qwen2.5 72B", "provider": "Alibaba",
            "description": "Alibaba's open-source model with strong coding, tool calling, and Ollama compatibility.",
            "parameters": "72B", "context_window": "128K",
            "key_features": ["Open source", "Tool calling", "Strong coding", "Ollama compatible"],
            "tool_calling": "Yes — function calling supported",
            "cost_tier": "Free", "suitability_score": 80,
            "why_this_model": "Top open-source pick for coding-heavy agentic pipelines.",
        },
    ]
