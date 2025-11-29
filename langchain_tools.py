# langchain_tools.py
from typing import List, Dict, Any
from hf_client import summarize_text, sentiment_text, nli_inference, classification_text
import re
import math

# === Heuristic helpers ===

LOADED_WORDS = [
    "unfortunately", "shockingly", "ridiculous", "outrageous", "disgrace", "heroic", "traitor",
    "obviously", "clearly", "no doubt", "without question", "allegedly", "so-called"
]

ABSOLUTE_WORDS = ["always", "never", "every", "none", "completely", "totally", "all"]

def split_sentences(text: str) -> List[str]:
    # naive sentence splitter — replace with nltk/spacy if you want
    s = re.split(r'(?<=[.!?])\s+', text.strip())
    return [seg.strip() for seg in s if seg.strip()]


def detect_loaded_phrases(sentence: str) -> List[str]:
    found = []
    low = sentence.lower()
    for w in LOADED_WORDS:
        if w in low:
            found.append(w)
    for a in ABSOLUTE_WORDS:
        if re.search(r'\b' + re.escape(a) + r'\b', low):
            found.append(a)
    return found


def compute_bias_score(evidence_flags: List[Dict[str, Any]]) -> int:
    """
    Combine heuristics into a 0-100 bias-ish score.
    More flags / stronger sentiment push score up.
    """
    score = 0.0
    for f in evidence_flags:
        # base + weighted
        if f["type"] == "loaded_word":
            score += 5 * len(f.get("items", []))
        if f["type"] == "strong_sentiment":
            score += 10 * (abs(f["score"]) / 1.0)  # sentiment score between 0..1
        if f["type"] == "nli_contradiction":
            score += 12
        if f["type"] == "absolutist":
            score += 6 * len(f.get("items", []))
    # clamp 0-100
    s = min(100, int(math.ceil(score)))
    return s


# === High-level analysis function ===

def analyze_article(text: str, config: dict = None) -> Dict[str, Any]:
    """
    Orchestrates calls to HF models and returns structured analysis.
    config can override model ids.
    """
    cfg = {
        "summarizer": "facebook/bart-large-cnn",
        "sentiment": "distilbert-base-uncased-finetuned-sst-2-english",
        "nli": "roberta-large-mnli",
        # optional political-leaning classifier (user can supply a custom model)
        "leaning_model": None,
    }
    if config:
        cfg.update(config)

    # 1) Summarize (short)
    summary = summarize_text(text, model=cfg["summarizer"])
    # 2) Sentiment for the whole article
    sentiment_out = sentiment_text(text, model=cfg["sentiment"])
    # some HF sentiment returns list-of-dict
    sentiment_summary = sentiment_out[0] if isinstance(sentiment_out, list) and sentiment_out else sentiment_out

    # 3) Sentence-level heuristics + NLI checks:
    sentences = split_sentences(text)
    evidence = []
    for s in sentences:
        flags = {}
        loaded = detect_loaded_phrases(s)
        if loaded:
            flags.setdefault("loaded", []).extend(loaded)
        # sentiment for the sentence (small calls, keep it short - optionally reduce calls with prefiltering)
        try:
            sent_sentiment = sentiment_text(s, model=cfg["sentiment"])
            sent_label = None
            sent_score = None
            if isinstance(sent_sentiment, list) and sent_sentiment:
                sent_label = sent_sentiment[0].get("label")
                sent_score = sent_sentiment[0].get("score")
            elif isinstance(sent_sentiment, dict):
                sent_label = sent_sentiment.get("label")
                sent_score = sent_sentiment.get("score")
            else:
                sent_label = None
            if sent_label:
                flags["sentiment_label"] = sent_label
                flags["sentiment_score"] = sent_score
                # strong sentiment = potential bias signal
                if sent_label.lower() in ["negative", "positive"] and (sent_score or 0) > 0.85:
                    flags.setdefault("strong_sentiment", True)
        except Exception:
            # skip sentence-level sentiment errors
            pass

        # Absolutist words
        absolutes = [w for w in ABSOLUTE_WORDS if re.search(r'\b' + re.escape(w) + r'\b', s.lower())]
        if absolutes:
            flags.setdefault("absolutist", []).extend(absolutes)

        # Simple NLI: test "This sentence is an opinion" vs "This sentence is a factual claim" - using the sentence as premise
        # Hypothesis: "This is an opinion" -> if entailment is high => subjective
        try:
            hypo = "This sentence expresses an opinion rather than an objectively verifiable fact."
            nli_res = nli_inference(s, hypo, model=cfg["nli"])
            # nli_res can be dict/list; try to find label & score
            # Many HF NLI returns list like [{"label":"ENTAILMENT","score":0.9},...]
            label = None
            score = None
            if isinstance(nli_res, list) and nli_res:
                label = nli_res[0].get("label")
                score = nli_res[0].get("score")
            elif isinstance(nli_res, dict):
                # some endpoints return keys: labels & scores etc.
                # try to search
                if "labels" in nli_res:
                    label = nli_res["labels"][0] if nli_res["labels"] else None
                if "scores" in nli_res:
                    score = nli_res["scores"][0] if nli_res["scores"] else None
            if label:
                flags["nli_label"] = label
                flags["nli_score"] = score
                if label.upper() in ("ENTAILMENT", "CONTRADICTION", "NEUTRAL"):
                    # if hypothesis about subjectivity is entailed -> it's opinion-like
                    if label.upper() == "ENTAILMENT" and (score or 0) > 0.7:
                        flags.setdefault("subjective", True)
                    if label.upper() == "CONTRADICTION" and (score or 0) > 0.7:
                        flags.setdefault("nli_contradiction", True)
        except Exception:
            pass

        # If there are any flags, add to evidence
        if flags:
            evidence.append({"sentence": s, "flags": flags})

    # Convert evidence into flag-list for scoring
    evidence_flags = []
    for e in evidence:
        f = e["flags"]
        if "loaded" in f:
            evidence_flags.append({"type": "loaded_word", "items": f["loaded"], "sentence": e["sentence"]})
        if f.get("strong_sentiment"):
            evidence_flags.append({"type": "strong_sentiment", "score": f.get("sentiment_score", 1.0), "sentence": e["sentence"]})
        if f.get("subjective"):
            evidence_flags.append({"type": "subjective", "sentence": e["sentence"], "score": f.get("nli_score")})
        if f.get("nli_contradiction"):
            evidence_flags.append({"type": "nli_contradiction", "sentence": e["sentence"], "score": f.get("nli_score")})
        if "absolutist" in f:
            evidence_flags.append({"type": "absolutist", "items": f["absolutist"], "sentence": e["sentence"]})

    bias_score = compute_bias_score(evidence_flags)

    # Optional: political leaning detection (if model provided)
    leaning = None
    leaning_conf = None
    # If user provided leaning model in cfg:
    if cfg.get("leaning_model"):
        try:
            leaning_res = classification_text(text, model=cfg["leaning_model"])
            # Expecting classification output with label & score
            if isinstance(leaning_res, list) and leaning_res:
                leaning = leaning_res[0].get("label")
                leaning_conf = leaning_res[0].get("score")
            elif isinstance(leaning_res, dict):
                leaning = leaning_res.get("label")
                leaning_conf = leaning_res.get("score")
        except Exception:
            leaning = None

    # Build suggestions: rewrite flagged sentences by removing loaded words / absolutist terms (simple heuristic)
    rewrites = []
    for ev in evidence_flags:
        s = ev["sentence"]
        # naive rewrite: remove loaded words
        new_s = s
        if "items" in ev:
            for item in ev["items"]:
                new_s = re.sub(r'\b' + re.escape(item) + r'\b', '', new_s, flags=re.IGNORECASE)
        # collapse whitespace and trim punctuation duplicates
        new_s = re.sub(r'\s+', ' ', new_s).strip()
        rewrites.append({"original": s, "rewrite": new_s, "reason": ev["type"]})

    return {
        "summary": summary,
        "sentiment": sentiment_summary,
        "evidence_flags": evidence_flags,
        "bias_score": bias_score,
        "leaning": leaning,
        "leaning_conf": leaning_conf,
        "rewrites": rewrites,
        "sentences_analyzed": len(sentences),
    }
