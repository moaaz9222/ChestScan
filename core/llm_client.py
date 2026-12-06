"""Multi-provider LLM client with Groq primary routing, retry logic, and fallbacks."""

import logging
import os
import re
import time
from typing import Dict, List

import requests
from dotenv import load_dotenv

from core.config import BASE_DIR

load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)
log = logging.getLogger(__name__)

GROQ_FALLBACK_MODELS: List[str] = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]


def _clean_reasoning_tags(text: str) -> str:
    """Remove optional <think>...</think> reasoning blocks emitted by reasoning models."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return cleaned.strip()


def get_llm_mode() -> str:
    """Resolve the active LLM mode from environment variables."""
    explicit_mode = os.environ.get("LLM_MODE", "").strip().lower()
    if explicit_mode:
        return explicit_mode
    if os.environ.get("GROQ_API_KEY", "").strip():
        return "groq"
    if os.environ.get("GEMINI_API_KEY", "").strip():
        return "gemini"
    if os.environ.get("HF_TOKEN", "").strip():
        return "hf_api"
    return "mock"


def get_active_provider_info() -> Dict[str, str]:
    """Return non-sensitive metadata describing the active LLM provider and model."""
    mode = get_llm_mode()
    if mode == "groq":
        model = os.environ.get("GROQ_MODEL", GROQ_FALLBACK_MODELS[0])
        return {"mode": "groq", "model": model, "configured": str(bool(os.environ.get("GROQ_API_KEY")))}
    if mode == "gemini":
        model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        return {"mode": "gemini", "model": model, "configured": str(bool(os.environ.get("GEMINI_API_KEY")))}
    if mode == "hf_api":
        model = os.environ.get("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct")
        return {"mode": "hf_api", "model": model, "configured": str(bool(os.environ.get("HF_TOKEN")))}
    if mode == "ollama":
        model = os.environ.get("LOCAL_LLM_MODEL", "qwen3:8b")
        return {"mode": "ollama", "model": model, "configured": "local"}
    return {"mode": "mock", "model": "deterministic-mock", "configured": "true"}


def _call_groq(prompt: str) -> str:
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY is not set in environment or .env.")

    primary = os.environ.get("GROQ_MODEL", GROQ_FALLBACK_MODELS[0]).strip()
    candidates = []
    for m in [primary] + GROQ_FALLBACK_MODELS:
        if m and m not in candidates:
            candidates.append(m)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    last_error = None

    for model_name in candidates:
        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 1500,
            "temperature": 0.2,
        }
        for attempt in range(3):
            try:
                resp = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=30,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    content = data["choices"][0]["message"].get("content") or ""
                    cleaned = _clean_reasoning_tags(content)
                    if cleaned:
                        return cleaned
                    last_error = RuntimeError(f"Groq model {model_name} returned empty content.")
                    break
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_error = RuntimeError(
                        f"Groq HTTP {resp.status_code} for {model_name}: {resp.text[:200]}"
                    )
                    log.warning("Transient Groq error (%s), attempt %d/3", resp.status_code, attempt + 1)
                    time.sleep(1.5)
                    continue
                last_error = RuntimeError(
                    f"Groq HTTP {resp.status_code} for {model_name}: {resp.text[:200]}"
                )
                break
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                last_error = exc
                log.warning("Groq network timeout/connection error (%s), attempt %d/3", exc, attempt + 1)
                time.sleep(1.5)

    raise RuntimeError(f"All Groq models failed. Last error: {last_error}")


def _call_gemini(prompt: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY is not set.")
    model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    resp = requests.post(
        url,
        json={"contents": [{"parts": [{"text": prompt}]}]},
        timeout=30,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Gemini API HTTP {resp.status_code}: {resp.text[:200]}")
    data = resp.json()
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return _clean_reasoning_tags(text)


def _call_hf_api(prompt: str) -> str:
    from huggingface_hub import InferenceClient

    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise EnvironmentError("HF_TOKEN is not set.")
    model = os.environ.get("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    client = InferenceClient(token=token)
    response = client.chat_completion(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=512,
        temperature=0.3,
    )
    reply = response.choices[0].message.content or ""
    cleaned = _clean_reasoning_tags(reply)
    if not cleaned:
        raise RuntimeError("Hugging Face API returned an empty response.")
    return cleaned


def _call_ollama(prompt: str) -> str:
    import ollama

    model = os.environ.get("LOCAL_LLM_MODEL", "qwen3:8b")
    response = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}])
    text = response.get("message", {}).get("content", "")
    cleaned = _clean_reasoning_tags(text)
    if not cleaned:
        raise RuntimeError("Ollama returned an empty response.")
    return cleaned


def _call_mock(_prompt: str) -> str:
    return (
        "MOCK_LLM_RESPONSE: Deterministic fallback output indicating normal RAG "
        "retrieval and routing without a live external LLM connection."
    )


def generate_llm_response(prompt: str) -> str:
    """Dispatch prompt generation to the configured LLM provider."""
    mode = get_llm_mode()
    log.info("Invoking LLM provider mode=%s", mode)
    if mode == "groq":
        return _call_groq(prompt)
    if mode == "gemini":
        return _call_gemini(prompt)
    if mode == "hf_api":
        return _call_hf_api(prompt)
    if mode == "ollama":
        return _call_ollama(prompt)
    if mode == "mock":
        return _call_mock(prompt)
    raise ValueError(f"Unsupported LLM_MODE: {mode}")
