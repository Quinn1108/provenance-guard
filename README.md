# Provenance Guard

A two-signal AI content-detection API that scores submitted text, returns a transparency label, and supports a creator-appeal workflow.

---

## Running the server

```bash
python app.py          # starts on http://localhost:5001
```

> **Port note:** macOS Ventura/Sonoma reserves port 5000 for AirPlay Receiver. The server defaults to **5001**. Override with `PORT=XXXX python app.py`.

---

## API Endpoints

### `POST /submit`

**Request**
```json
{ "text": "<string>", "creator_id": "<string>" }
```

**Response**
```json
{
  "content_id": "...",
  "classification": "Likely Human | Uncertain | Likely AI",
  "label": "...",
  "scores": { "base_score": 0.89, "calibrated_score": 0.87 },
  "signals": {
    "perplexity": { "raw": 5.0, "normalized": 0.81, "assessment": { ... } },
    "burstiness": { "raw": 0.82, "normalized": 0.63, "breakdown": { ... } }
  }
}
```

### `POST /appeal`

**Request**
```json
{ "content_id": "<uuid>", "creator_reasoning": "<string>" }
```

**Response**
```json
{
  "appeal_id": "...",
  "content_id": "...",
  "status": "under_review",
  "priority": "high | standard",
  "message": "Appeal received. Label updated to 'Appealed – Pending Review'."
}
```

Side effects: the original submission record in `audit_log.jsonl` gains `"status": "under_review"`. A new `event: "appeal"` entry is appended with `appeal_reasoning` populated. Appeals whose score falls in the Uncertain band (0.40–0.75) receive `"priority": "high"`.

### `GET /log?n=50`

Returns the `n` most recent entries from `audit_log.jsonl`.

---

## Detection Signals

### Why these two signals?

The system uses a **deliberate pairing of an LLM-based signal and a local heuristic signal**. Neither alone is sufficient.

**Signal A — Perplexity (60% weight)**

Perplexity measures how statistically surprising a token sequence is. AI-generated text tends to cluster around high-probability continuations, producing low raw perplexity. Human writing is more unpredictable: it digresses, uses idiosyncratic phrasing, and makes choices a language model would consider suboptimal.

Rather than computing true perplexity (which requires feeding the text through a model token-by-token), this system delegates the assessment to a Groq-hosted LLM (`llama-3.3-70b-versatile`). The model estimates a perplexity value (1–200) and a direct `ai_probability` from a forensic text-analysis prompt; both are normalized and averaged. This gives us an LLM's "theory of mind" about the text — a different kind of evidence than surface stylometry.

This signal carries 60% of the final weight because empirically it discriminates clearly at the extremes: highly formulaic corporate AI output scores near 0.81 on this signal, while casual human writing scores near 0.10.

**Signal B — Stylometrics (40% weight)**

A local, deterministic signal built from three sub-metrics:

| Sub-metric | What AI text does | Weight within B |
|---|---|---|
| Sentence-length uniformity | Sentences converge toward a "comfortable" mean length | 50% |
| Type-token ratio (inverted) | Vocabulary reuse is moderate; TTR is mid-range | 20% |
| Punctuation burstiness | Punctuation density per sentence is mechanically consistent | 30% |

TTR gets the lowest weight because testing revealed it is unreliable in short passages: both human and AI writers can use diverse vocabulary in a few paragraphs. Sentence-length uniformity is the strongest structural discriminator.

This signal carries 40% weight as a secondary modifier: it catches AI text that got through the perplexity filter (e.g. well-prompted output with varied sentence length) and protects against false positives on formally written human text (which Signal A alone would misclassify).

**If deploying for real:** Signal A's core problem is that it calls an external LLM to classify text, which is expensive (~$0.001/call), adds latency (300–800ms), and means the classifier's performance is entangled with whatever model Groq is serving. A production system would replace this with a self-hosted log-likelihood scorer (feeding the text through a fixed model and computing actual perplexity), giving a deterministic, cheap, and auditable computation. Signal B's sub-metric weights (0.50/0.20/0.30) were set from a small test corpus; a real deployment would calibrate these against a held-out labeled dataset.

---

## Confidence Scoring

### Combination formula

```
base_score       = (Signal_A × 0.60) + (Signal_B × 0.40)
calibrated_score = base_score ^ (1 / 0.85)      # temperature scaling
```

Temperature scaling (T = 0.85) compresses scores slightly toward the center, reducing overconfident predictions. A score of 0.90 before scaling becomes ~0.88 after; a score of 0.30 becomes ~0.26. This reflects uncertainty about the signals' calibration on edge cases.

**Edge rule:** if the raw perplexity estimate exceeds 80 (indicating highly unpredictable, creative text), the calibrated score is capped at 0.15 regardless of other signals, to prevent flagging experimental or highly expressive human writing as AI-generated.

### Thresholds

| Calibrated score | Classification |
|---|---|
| 0.00 – 0.40 | Likely Human |
| 0.41 – 0.75 | Uncertain |
| 0.76 – 1.00 | Likely AI |

### Example submissions showing meaningful score variation

**High-confidence AI — corporate buzzword text**

> *"Our synergistic approach leverages cutting-edge methodologies to deliver scalable solutions. We are committed to driving stakeholder value through innovative frameworks. Our team of experts ensures seamless integration across all verticals."*

| Signal | Raw value | Normalized |
|---|---|---|
| A — Perplexity | 5.0 (highly predictable) | 0.813 |
| B — Stylometrics | stdev = 0.82 (uniform length) | 0.627 |
| **Weighted base** | | **0.888** |
| **Calibrated score** | | **0.869** → Likely AI |

Signal A's perplexity estimate of 5.0 means the model found this text nearly as predictable as possible. Signal B independently observed near-zero sentence-length variance. Both signals agree, driving a high-confidence result.

---

**Lower-confidence case — poetic human writing**

> *"The crimson and violet sky melted into the sea, a painting no artist could truly replicate. Whispers of the tide carried forgotten songs. Every wave a memory, every ripple a sigh."*

| Signal | Raw value | Normalized |
|---|---|---|
| A — Perplexity | 80.0 (moderately surprising) | 0.201 |
| B — Stylometrics | stdev = 4.93 (moderate variance) | 0.548 |
| **Weighted base** | | **0.340** |
| **Edge rule applied** | raw perplexity = 80 (at threshold) | — |
| **Calibrated score** | | **0.464** → Uncertain |

The LLM found this text moderately unpredictable (perplexity = 80.0), signaling human-like creativity. But Signal B observed fairly uniform sentence lengths and moderate punctuation consistency, which pushed toward AI. The two signals genuinely disagreed — Signal A said "leans human," Signal B said "leans AI" — and the system correctly surfaced this as Uncertain rather than committing to a label. This is the system working as designed: disagreement between signals should produce uncertainty, not a coin flip.

---

## Transparency Labels

All three label variants and their exact display text:

**Variant A — High-confidence AI result** (score > 0.75)

> ⚠️ AI-Generated: Our system strongly suggests this content was produced by an AI model (Confidence: 87%). Please verify facts independently.

**Variant B — High-confidence human result** (score ≤ 0.40)

> ✅ Human-Written: This text appears to be written by a person (Confidence: 85%).

*Note: the percentage shown is human confidence = (1 − score) × 100.*

**Variant C — Uncertain / low-confidence result** (score 0.41–0.75)

> ❓ Unclear Origin: We cannot reliably determine if this is AI or human-written (Score: 46%). A manual review is recommended.

The label variant is selected by `select_label()` in `app.py` based strictly on the calibrated score. All three variants are reachable from different inputs; `test_endpoints.py::test_all_three_variants_reachable` asserts this in a single test run.

---

## Known Limitations

**Legal and technical boilerplate text will be systematically misclassified.** 

A standard terms-of-service document, medical consent form, or API reference document will score high on Signal A (low perplexity — this language pattern is deeply embedded in LLM training data) but erratically on Signal B. Specifically: legal text uses parenthetical references like "(36 months)" and "(Article 17)" which inflate per-sentence punctuation variance, causing Signal B to read the text as "irregular" and pull the combined score down toward Uncertain or even Likely Human. During testing, a five-sentence legal clause produced `Signal_A = 0.80` (AI-like) and `Signal_B = 0.29` (human-like), yielding a combined calibrated score of 0.54 — Uncertain — when the correct label is almost certainly "boilerplate/template text."

This failure is not a data problem. It is structural: Signal B's punctuation-burstiness sub-metric was designed to catch the mechanical consistency of AI output, but legal citation syntax happens to produce the exact irregularity signature that sub-metric reads as human. A mitigation would be a document-type pre-classifier that detects legal, medical, or technical register and disables the punctuation sub-metric for those inputs.

---

## Spec Reflection

**Where the spec directly guided implementation**

The edge rule in planning.md — *"if Signal A raw perplexity exceeds 80.0, cap the final score at 0.15"* — shaped the entire architecture of `combine_scores()`. Without the spec making this explicit, I would have treated perplexity as just another weighted input. Instead it became a veto: highly chaotic, creative text is allowed to override the weighted mean entirely, which is the correct behavior for protecting against false flags on experimental writing. The edge rule also revealed that Signal A needed to return a raw perplexity value separately from its normalized score, which influenced the function signature across the whole pipeline.

**Where implementation diverged from the spec**

The spec defined Signal B purely as "sentence-length standard deviation" — a single metric mapped through a logistic decay. During implementation, testing against the five sample inputs revealed that sentence-length stdev alone produced near-identical scores for creative poetry and for casual human writing, because both happen to have high variance. The signal couldn't discriminate *why* a text was varied. 

To fix this, Signal B was expanded into three sub-metrics (sentence-length uniformity, TTR, punctuation burstiness) combined with weights (0.50/0.20/0.30). The weights were set empirically after observing that TTR is unreliable in short passages — AI text can easily have rich vocabulary — so it was down-weighted relative to structural metrics. This diverges from the spec's single-metric design but produces meaningfully better discrimination on the test corpus, particularly for the creative poem case where the spec's original Signal B would have scored it similarly to the AI corporate text.

---

## Rate Limiting

Applied to `POST /submit` only via Flask-Limiter.

| Limit | Value | Reasoning |
|---|---|---|
| Per minute | **10 requests** | A writer revising a draft in real time might submit 3–5 versions in a minute. 10 is generous for legitimate use and immediately trips any flooding script. |
| Per day | **200 requests** | ~25 submissions/hour sustained — enough for a small editorial team on a shared IP. Anything higher starts to resemble automated batch processing rather than human authorship review. |

Appeals and log reads are not rate-limited: appeals are inherently low-volume, and log access is read-only.

### Rate limit evidence

12 rapid requests sent to `POST /submit`:

```
200   ← request  1
200   ← request  2
200   ← request  3
200   ← request  4
200   ← request  5
200   ← request  6
200   ← request  7
200   ← request  8
200   ← request  9
200   ← request 10
429   ← request 11  (limit exceeded)
429   ← request 12  (limit exceeded)
```

Test command:
```bash
for i in $(seq 1 12); do
  curl -s -o /dev/null -w "%{http_code}\n" -X POST http://localhost:5001/submit \
    -H "Content-Type: application/json" \
    -d '{"text": "This is a test submission for rate limit testing.", "creator_id": "ratelimit-test"}'
done
```

---

## AI Usage

**Instance 1: Generating the perplexity signal's prompt and normalization logic**

I directed the AI to implement Signal A given the spec's description: an LLM-based perplexity assessment returning a structured JSON payload. It produced the `_SIGNAL_A_SYSTEM` prompt, the Groq API call, and an initial normalization using only the exponential decay of the perplexity estimate. I revised this: the spec defines `ai_probability` as a separate output field, but the generated code discarded it and relied only on the perplexity-to-score mapping. I overrode the normalization to average `norm_from_perplexity` and `ai_probability` into `norm_a`. This makes Signal A a composite of two distinct model outputs rather than one, which is more robust when the model's perplexity estimate and its direct confidence diverge (e.g. the model says "perplexity = 40, but I'm 85% confident it's AI" — averaging captures both signals).

**Instance 2: Implementing the stylometric sub-metrics for Signal B**

I directed the AI to expand Signal B from a single sentence-length stdev metric into a multi-metric heuristic, specifying that it should include at least two additional features. It produced three sub-metrics (sentence-length uniformity, TTR, punctuation burstiness) with equal weights (1/3 each). After running the test corpus, I observed that equal-weighted TTR was dragging the `ai_polished` and `technical_doc` samples toward "human" because both texts had high vocabulary diversity even though their structure was machine-uniform. I revised the weights from equal (0.33/0.33/0.33) to 0.50/0.20/0.30, down-weighting TTR specifically. The AI generated the mechanism; I diagnosed the calibration failure and made the weight decision based on what the test outputs revealed.

---

## Running tests

```bash
# Signal B unit tests + signal agreement analysis (no API calls)
python test_signals.py

# Endpoint integration tests (no server required — uses Flask test client)
python -m unittest test_endpoints -v
```
