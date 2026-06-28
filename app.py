import json
import math
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, request, jsonify
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

from signals import score_perplexity, score_burstiness

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Rate limiting — applied to POST /submit only.
#
# 10 per minute  — generous for a single writer revising a draft;
#                  immediately trips any automated flooding script.
# 200 per day    — ~25 submissions/hour sustained, enough for a small
#                  editorial team on a shared IP; too low for mass scraping.
# ---------------------------------------------------------------------------
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=[],
    storage_uri="memory://",
)

AUDIT_LOG_PATH = Path(os.getenv("AUDIT_LOG_PATH", "audit_log.jsonl"))

# In-memory index for appeal lookups (keyed by content_id)
audit_log = []
appeals = {}



def _write_audit_entry(entry: dict) -> None:
    """Append one JSON line to the audit log file."""
    with AUDIT_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def _update_submission_status(content_id: str, status: str) -> None:
    """
    Rewrite audit_log.jsonl so the original submission entry for content_id
    carries the new status field. Also updates the in-memory list.
    """
    # Update in-memory entry
    for entry in audit_log:
        if entry.get("event") == "submission" and entry.get("content_id") == content_id:
            entry["status"] = status

    if not AUDIT_LOG_PATH.exists():
        return

    lines = AUDIT_LOG_PATH.read_text(encoding="utf-8").splitlines()
    updated = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            updated.append(line)
            continue
        if entry.get("event") == "submission" and entry.get("content_id") == content_id:
            entry["status"] = status
        updated.append(json.dumps(entry))
    AUDIT_LOG_PATH.write_text("\n".join(updated) + "\n", encoding="utf-8")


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
    """
    Map a calibrated confidence score [0, 1] to a classification and the
    exact transparency label text specified in planning.md.

    Thresholds (from planning.md §2):
      0.00 – 0.40  →  Likely Human   (green label)
      0.41 – 0.75  →  Uncertain      (grey/yellow label)
      0.76 – 1.00  →  Likely AI      (red label)

    Confidence percentages:
      Likely Human  →  human confidence = (1 - score) × 100
      Uncertain     →  raw score × 100   (neutral framing)
      Likely AI     →  score × 100
    """
    pct = round(score * 100)
    human_pct = round((1 - score) * 100)

    if score <= 0.40:
        return {
            "classification": "Likely Human",
            "label": (
                f"✅ Human-Written: This text appears to be written by a person "
                f"(Confidence: {human_pct}%)."
            ),
        }
    elif score <= 0.75:
        return {
            "classification": "Uncertain",
            "label": (
                f"❓ Unclear Origin: We cannot reliably determine if this is AI or "
                f"human-written (Score: {pct}%). A manual review is recommended."
            ),
        }
    else:
        return {
            "classification": "Likely AI",
            "label": (
                f"⚠️ AI-Generated: Our system strongly suggests this content was "
                f"produced by an AI model (Confidence: {pct}%). "
                f"Please verify facts independently."
            ),
        }


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.post("/submit")
@limiter.limit("10 per minute; 200 per day")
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

    # --- 3b: Signal B – Burstiness / Stylometrics ---
    raw_variance, norm_b, burstiness_breakdown = score_burstiness(text)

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
            "name": "perplexity",
            "raw_perplexity": round(raw_perplexity, 4),
            "normalized_score": round(norm_a, 4),
            "weight": WEIGHT_A,
            "weighted_contribution": round(norm_a * WEIGHT_A, 4),
            "ai_probability": perplexity_assessment.get("ai_probability"),
            "reasoning": perplexity_assessment.get("reasoning"),
            "predictability_indicators": perplexity_assessment.get("predictability_indicators", []),
            "unpredictability_indicators": perplexity_assessment.get("unpredictability_indicators", []),
            "error": perplexity_assessment.get("error"),
        },
        "signal_2": {
            "name": "stylometrics",
            "raw_sentence_length_stdev": burstiness_breakdown["sentence_length_stdev"],
            "normalized_score": round(norm_b, 4),
            "weight": WEIGHT_B,
            "weighted_contribution": round(norm_b * WEIGHT_B, 4),
            "breakdown": burstiness_breakdown,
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
            "burstiness": {
                "raw": round(raw_variance, 4),
                "normalized": round(norm_b, 4),
                "breakdown": burstiness_breakdown,
            },
        },
        "scores": scores,
        "classification": label_info["classification"],
        "label": label_info["label"],
    }

    return jsonify(response_payload), 200


def _find_submission(content_id: str) -> dict | None:
    """
    Look up a submission by content_id.

    Checks the in-memory list first (fast path for entries created this
    session), then falls back to scanning the persisted audit log file so
    that appeals work across server restarts.
    """
    # Fast path: in-memory index
    match = next(
        (e for e in audit_log
         if e.get("event") == "submission" and e.get("content_id") == content_id),
        None,
    )
    if match:
        return match

    # Slow path: scan the .jsonl file
    if not AUDIT_LOG_PATH.exists():
        return None
    with AUDIT_LOG_PATH.open(encoding="utf-8") as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                entry = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if entry.get("event") == "submission" and entry.get("content_id") == content_id:
                return entry
    return None


@app.post("/appeal")
def appeal():
    """
    POST /appeal
    Body: { "content_id": "<uuid>", "creator_reasoning": "<string>" }

    Per planning.md §4:
    - Locates the original submission (in-memory or from the .jsonl file).
    - Updates the original submission's status to "under_review" in both
      the in-memory list and the persisted audit_log.jsonl.
    - Appends a structured appeal entry (event: "appeal") to audit_log.jsonl
      alongside the original decision record.
    - Auto-prioritises appeals whose original score falls in the Uncertain
      band (0.40–0.75), per the priority-queue rule.
    - Returns a JSON confirmation with the appeal_id and new status.
    """
    body = request.get_json(silent=True)
    if not body or "content_id" not in body or "creator_reasoning" not in body:
        return jsonify({"error": "Request body must include 'content_id' and 'creator_reasoning'."}), 400

    content_id: str = body["content_id"]
    reasoning: str = body["creator_reasoning"]

    if not reasoning.strip():
        return jsonify({"error": "'creator_reasoning' must not be empty."}), 422

    original = _find_submission(content_id)
    if original is None:
        return jsonify({"error": f"content_id '{content_id}' not found."}), 404

    original_score = original["scores"]["calibrated_score"]
    original_classification = original.get("classification", "unknown")

    # Appeals in the Uncertain band are auto-prioritised (planning.md §4)
    priority = "high" if 0.40 < original_score <= 0.75 else "standard"

    appeal_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).isoformat()

    # 1. Update the original submission's status in storage
    _update_submission_status(content_id, "under_review")

    # 2. Append appeal entry alongside the original decision
    appeal_entry = {
        "event": "appeal",
        "appeal_id": appeal_id,
        "content_id": content_id,
        "creator_id": original.get("creator_id"),
        "timestamp": timestamp,
        "original_score": original_score,
        "original_classification": original_classification,
        "appeal_reasoning": reasoning,
        "status": "under_review",
        "priority": priority,
    }

    appeals[appeal_id] = appeal_entry
    audit_log.append(appeal_entry)
    _write_audit_entry(appeal_entry)

    return jsonify({
        "appeal_id": appeal_id,
        "content_id": content_id,
        "original_classification": original_classification,
        "status": "under_review",
        "priority": priority,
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
    # Port 5000 is occupied by macOS AirPlay Receiver; use 5001.
    port = int(os.getenv("PORT", 5001))
    app.run(debug=True, port=port)
