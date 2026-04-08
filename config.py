import os

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Model used by agents — auto-selected from installed models
DEFAULT_MODEL   = "llama3.2"
FALLBACK_MODELS = ["llama3.2", "llama3.1", "llama3", "mistral", "qwen2.5", "qwen2", "phi3", "gemma2"]

APP_SECRET_KEY  = "agentlens-sdk-ollama-2024"
