# hf_client.py
import os
import requests
from typing import Any, Dict, Optional

HF_API = "https://api-inference.huggingface.co/models/{}"
HF_TOKEN = os.getenv("HF_API_TOKEN")  # Must be set by user

if not HF_TOKEN:
    raise EnvironmentError("Set HF_API_TOKEN environment variable with your Hugging Face token.")

HEADERS = {"Authorization": f"Bearer {HF_TOKEN}"}


def call_hf_model(model_id: str, payload: dict, timeout: int = 60) -> Dict[str, Any]:
    """
    Call the Hugging Face Inference API for the specified model_id.
    Returns parsed JSON response (or raises if non-200).
    """
    url = HF_API.format(model_id)
    resp = requests.post(url, headers=HEADERS, json=payload, timeout=timeout)
    try:
        resp.raise_for_status()
    except Exception as e:
        # pass through error and helpful info
        raise RuntimeError(f"Hugging Face request failed for model {model_id}: {e}\n{resp.text}")
    return resp.json()


def summarize_text(text: str, model: str = "facebook/bart-large-cnn", max_length: int = 120) -> str:
    payload = {"inputs": text, "parameters": {"max_length": max_length, "min_length": 30, "do_sample": False}}
    out = call_hf_model(model, payload)
    # Output format depends on model - standard summarization returns list of dicts
    if isinstance(out, list) and "summary_text" in out[0]:
        return out[0]["summary_text"]
    if isinstance(out, dict) and "generated_text" in out:
        return out["generated_text"]
    # fallback
    return str(out)


def sentiment_text(text: str, model: str = "distilbert-base-uncased-finetuned-sst-2-english") -> Dict[str, Any]:
    payload = {"inputs": text}
    out = call_hf_model(model, payload)
    return out  # usually list of {label,score}


def nli_inference(premise: str, hypothesis: str, model: str = "roberta-large-mnli") -> Dict[str, Any]:
    # NLI model expects an input as [premise, hypothesis] for some HF endpoints, but API also accepts strings in many cases.
    payload = {"inputs": {"premise": premise, "hypothesis": hypothesis}}
    # Many HF NLI models accept a concatenated string — we will try both fallback formats if needed.
    try:
        out = call_hf_model(model, payload)
    except Exception:
        # fallback to concatenated text format for some endpoints
        payload2 = {"inputs": f"{premise}\n\nHypothesis: {hypothesis}"}
        out = call_hf_model(model, payload2)
    return out


def classification_text(text: str, model: str) -> Dict[str, Any]:
    """Generic text classification wrapper (labelled models)."""
    payload = {"inputs": text}
    return call_hf_model(model, payload)
