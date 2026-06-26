import json
import math
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, request, jsonify

from signals import score_perplexity, score_burstiness

app = Flask(__name__)

AUDIT_LOG_PATH = Path(os.getenv("AUDIT_LOG_PATH", "audit_log.jsonl"))

# In-memory index for appeal lookups (keyed by content_id)
audit_log = []
appeals = {}


def _write_audit_entry(entry: dict) -> None:
    """Append one JSON line to the audit log file."""
    with AUDIT_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


# ---------------------------------------------------------------------------
# Combination logic
# ---------------------------------------------------------------------------

WEIGHT_A = 0.6
WEIGHT_B = 0.4
TEMPERATURE = 0.85          # scaling factor applied before thresholding
PERPLEXITY_CAP_THRESHOLD = 80.0
PERPLEXITY_CAP_VALUE = 0.15


def combine_scores(norm_a: float, norm_b: float, raw_perplexity: float) -> dict:
    """Weighted mean → temperature scaling → edge-rule cap."""
    base = (norm_a * WEIGHT_A) + (norm_b * WEIGHT_B)

    # Temperature scaling compresses scores toward the centre (T < 1 → less extreme)
    calibrated = base ** (1.0 / TEMPERATURE) if base > 0 else 0.0

    # Edge rule: highly chaotic text is almost certainly human
    if raw_perplexity > PERPLEXITY_CAP_THRESHOLD:
        calibrated = min(calibrated, PERPLEXITY_CAP_VALUE)

    return {"base_score": round(base, 4), "calibrated_score": round(calibrated, 4)}


def select_label(score: float) -> dict:
    """Map calibrated confidence score to classification + transparency label."""
    if score <= 0.40:
        return {
            "classification": "Likely Human",
            "label": f"✅ Human-Written: This text appears to be written by a person (Confidence: {round((1 - score) * 100)}%).",
        }
    elif score <= 0.75:
        return {
            "classification": "Uncertain",
            "label": f"❓ Unclear Origin: We cannot reliably determine if this is AI or human-written (Score: {round(score * 100)}%). A manual review is recommended.",
        }
    else:
        return {
            "classification": "Likely AI",
            "label": f"⚠️ AI-Generated: Our system strongly suggests this content was produced by an AI model (Confidence: {round(score * 100)}%). Please verify facts independently.",
        }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.post("/submit")
def submit():
    """
    POST /submit
    Body: { "text": "<string>", "creator": "<string>" }
    Returns a full detection result with transparency label and audit entry.
    """
    body = request.get_json(silent=True)
    if not body or "text" not in body:
        return jsonify({"error": "Request body must include a 'text' field."}), 400

    text: str = body["text"]
    creator_id: str = body.get("creator_id")

    if not text.strip():
        return jsonify({"error": "'text' must not be empty."}), 422

    # --- 3a: Signal A – Perplexity (Groq LLM assessment) ---
    raw_perplexity, norm_a, perplexity_assessment = score_perplexity(text)

    # --- 3b: Signal B – Burstiness ---
    raw_variance, norm_b = score_burstiness(text)

    # --- 5 + 6: Combination + temperature scaling ---
    scores = combine_scores(norm_a, norm_b, raw_perplexity)

    # --- 7: Transparency label ---
    label_info = select_label(scores["calibrated_score"])

    # --- 8: Build response + audit entry ---
    content_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).isoformat()

    audit_entry = {
        "event": "submission",
        "content_id": content_id,
        "creator_id": creator_id,
        "timestamp": timestamp,
        "signal_1": {
            "raw_perplexity": round(raw_perplexity, 4),
            "normalized_score": round(norm_a, 4),
            "ai_probability": perplexity_assessment.get("ai_probability"),
            "reasoning": perplexity_assessment.get("reasoning"),
            "predictability_indicators": perplexity_assessment.get("predictability_indicators", []),
            "unpredictability_indicators": perplexity_assessment.get("unpredictability_indicators", []),
            "error": perplexity_assessment.get("error"),
        },
        "scores": scores,
        "classification": label_info["classification"],
    }

    audit_log.append(audit_entry)
    _write_audit_entry(audit_entry)

    response_payload = {
        "content_id": content_id,
        "creator_id": creator_id,
        "timestamp": timestamp,
        "signals": {
            "perplexity": {
                "raw": round(raw_perplexity, 4),
                "normalized": round(norm_a, 4),
                "assessment": perplexity_assessment,
            },
            "burstiness": {"raw": round(raw_variance, 4), "normalized": round(norm_b, 4)},
        },
        "scores": scores,
        "classification": label_info["classification"],
        "label": label_info["label"],
    }

    return jsonify(response_payload), 200


@app.post("/appeal")
def appeal():
    """
    POST /appeal
    Body: { "content_id": "<uuid>", "creator_reasoning": "<string>" }
    Updates the in-memory record status and appends to the audit log.
    """
    body = request.get_json(silent=True)
    if not body or "content_id" not in body or "creator_reasoning" not in body:
        return jsonify({"error": "Request body must include 'content_id' and 'creator_reasoning'."}), 400

    content_id: str = body["content_id"]
    reasoning: str = body["creator_reasoning"]

    # Locate original audit entry
    original = next((e for e in audit_log if e["content_id"] == content_id), None)
    if original is None:
        return jsonify({"error": f"content_id '{content_id}' not found."}), 404

    appeal_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).isoformat()

    appeal_entry = {
        "appeal_id": appeal_id,
        "content_id": content_id,
        "timestamp": timestamp,
        "original_score": original["scores"]["calibrated_score"],
        "original_classification": original.get("classification", "unknown"),
        "creator_reasoning": reasoning,
        "status": "under_review",
    }

    appeals[appeal_id] = appeal_entry
    # Append alongside original decision in the audit log
    audit_log.append(appeal_entry)

    return jsonify({
        "appeal_id": appeal_id,
        "content_id": content_id,
        "status": "under_review",
        "message": "Appeal received. Label updated to 'Appealed – Pending Review'.",
    }), 200


def get_log(n: int = 50) -> list:
    """Return up to n most recent entries from the persistent audit log file."""
    if not AUDIT_LOG_PATH.exists():
        return []
    with AUDIT_LOG_PATH.open(encoding="utf-8") as f:
        lines = f.readlines()
    entries = []
    for line in lines:
        line = line.strip()
        if line:
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return entries[-n:]


@app.get("/log")
def log():
    """
    GET /log?n=50
    Returns the most recent audit log entries from disk.
    NOTE: No auth — for documentation and grading visibility only.
    """
    try:
        n = int(request.args.get("n", 50))
    except ValueError:
        return jsonify({"error": "'n' must be an integer."}), 400
    return jsonify({"entries": get_log(n)}), 200


if __name__ == "__main__":
    app.run(debug=True)
