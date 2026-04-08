"""
ollama_client.py
----------------
Thin wrapper around the Ollama REST API used by all agents.
Provides:
  - chat()        → single-turn chat completion
  - list_models() → installed model names
  - is_running()  → health check
  - best_model()  → pick the best available model
"""

import requests
from config import OLLAMA_BASE_URL, FALLBACK_MODELS


def is_running() -> bool:
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def list_models() -> list[dict]:
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if r.status_code != 200:
            return []
        models = []
        for m in r.json().get("models", []):
            name = m.get("name", "")
            details = m.get("details", {})
            models.append({
                "name": name,
                "parameters": details.get("parameter_size", "Unknown"),
                "quantization": details.get("quantization_level", "Unknown"),
                "family": details.get("family", "Unknown"),
                "size_gb": round(m.get("size", 0) / 1e9, 2),
            })
        return models
    except Exception:
        return []


def best_model(preferred: str = None) -> str | None:
    installed = {m["name"].split(":")[0]: m["name"] for m in list_models()}
    if preferred:
        base = preferred.split(":")[0]
        if base in installed:
            return installed[base]
    for m in FALLBACK_MODELS:
        if m in installed:
            return installed[m]
    return list(installed.values())[0] if installed else None


def chat(model: str, system: str, user: str, temperature: float = 0.2) -> str:
    """Send a chat message and return the assistant's text response."""
    try:
        r = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": model,
                "messages": [
                    {"role": "system",    "content": system},
                    {"role": "user",      "content": user},
                ],
                "stream": False,
                "options": {"temperature": temperature, "num_predict": 3000},
            },
            timeout=180,
        )
        if r.status_code == 200:
            return r.json().get("message", {}).get("content", "")
        return ""
    except Exception as e:
        return ""


def generate(model: str, prompt: str) -> str:
    """Raw generate (for live model testing from UI)."""
    try:
        r = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False},
            timeout=60,
        )
        if r.status_code == 200:
            return r.json().get("response", "No response.")
        return f"Error: HTTP {r.status_code}"
    except Exception as e:
        return f"Ollama error: {e}"
