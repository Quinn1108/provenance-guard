# AI Content Detection System: Implementation Plan

## 1. Detection Signals
*Instructions: Define the quantitative metrics your system will use to detect AI-generated content.*

### Signal A: [e.g., Perplexity Score]
- **What it measures:** Measures the statistical predictability of the token sequence; AI text typically has lower perplexity.
- **Output format:** Continuous Score (0 to 1), where 1 indicates a high probability of being AI.
- **Raw output range:** 1.0 to ∞ (Lower raw values = more predictable/more likely AI), Raw perplexity (x) is mapped to the 0–1 range using an exponential decay function:
- **Role in final score:** High weight (60%) – Primary discriminator.

### Signal B: [e.g., Burstiness (Sentence Length Variance)]
- **What it measures:** The variance in sentence length and grammatical structure. Human writing features high burstiness (mix of long and short sentences), while AI text tends to be highly uniform.
- **Output format:** Continuous Score (0 to 1, where 1 indicates low variance/high uniformity, typical of AI).
- **Raw output range:** 0.0 to 50.0+ (Standard deviation of sentence lengths). Mapped to a 0–1 scale.
- **Role in final score:** Low weight (40%) – Secondary modifier to catch highly uniform text structures.

### Combination Logic
- **Method:** Weighted Arithmetic Mean (applied to the normalized 0–1 scores).
- **Formula (conceptual):** `Confidence = (A * 0.6) + (B * 0.4)
- **Edge rule:** If Signal A (Raw Perplexity) exceeds a threshold of 80.0 (indicating highly chaotic, unpredictable language), the final AI Confidence Score is automatically capped at 0.15, regardless of what Signals B score, to protect against false flags on highly creative human writing.

---

## 2. Uncertainty Representation
*Instructions: Define the meaning of the score and the thresholds for classification.*

### Interpretability
- **What does 0.6 mean?**  
  A final score of 0.6 means the system calculates a 60% probability that the text is AI-generated. On our scale, this falls directly into the Uncertain zone. This indicates that while the text leans towards predictable AI patterns, it still exhibits a significant amount of sentence length variance (burstiness) or vocabulary diversity that overlaps heavily with human writing styles

### Calibration Mapping
- **Raw Signal to Calibrated Score:**  
  Raw perplexity values (1.0 to ∞) are first passed through an exponential decay function $$A_{\text{norm}} = e^{-\lambda(x-1)}$$ sto map them inversely to a standardized 0–1 scale (where a lower raw perplexity results in a score closer to 1.0). These normalized individual signal scores are then combined using a Weighted Arithmetic Mean to output a final unified probability between 0 and 1.
- **Score Capping (Edge Rule)**: To protect against false positives on highly creative human writing, an implicit safety check is applied: if the raw perplexity is exceptionally high (>80.0), the final combined score is automatically capped at 0.15 (Likely Human), overriding any other signal weights.

### Threshold Definitions
| Range (Score) | Classification | Action |
| :--- | :--- | :--- |
| **0.00 – 0.40** | **Likely Human** | Show green label. No flag. |
| **0.41 – 0.75** | **Uncertain** | Show grey/yellow label. Require human review. |
| **0.76 – 1.00** | **Likely AI** | Show red label. Flag for potential moderation. |

---

## 3. Transparency Label Design
*Instructions: Write the exact user-facing text for the three classification outcomes.*

### Label Variant A: High-Confidence AI Result
>  "⚠️ AI-Generated: Our system strongly suggests this content was produced by an AI model (Confidence: 92%). Please verify facts independently."*

### Label Variant B: High-Confidence Human Result
>  "✅ Human-Written: This text appears to be written by a person (Confidence: 85%)."*

### Label Variant C: Uncertain / Low-Confidence Result
> "❓ Unclear Origin: We cannot reliably determine if this is AI or human-written (Score: 55%). A manual review is recommended."*

---

## 4. Appeals Workflow
*Instructions: Define the process for users to dispute a label.*

### Who can submit an appeal?
- End-users (content authors)
- Platform moderators
- Enterprise admins
- Open to all logged-in users

### Information required for appeal
- Submission ID / URL
- Justification text (why they believe the label is wrong)
- Optional: Upload proof (e.g., revision history, draft screenshots)

### System Actions on Receipt
- **Status Change:** Label changes from 'Likely AI' to 'Appealed – Pending Review' in the UI.
- **Logging:** Appeal ID, timestamp, user_id, original score, reason text, and the state of the text at the time of flagging are logged to the Appeals DB.
- **Priority queue:** Appeals with score between 0.4–0.6 (Uncertain) are auto-prioritized over high-confidence flags.

### Human Reviewer Interface
- **View:** Reviewer sees: Original text, raw signal breakdown (A, B, C), combined score, user appeal text, and side-by-side comparison with similar known cases.
- **Actions:** Override label to Human/AI, Reject appeal, or Escalate to senior reviewer.
- **Feedback loop:** Reviewer's decision is fed back into the retraining dataset for the next calibration cycle.

---

## 5. Anticipated Edge Cases
*Instructions: Identify specific, nuanced failure scenarios.*

### Edge Case 1: Highly Repetitive Poetry
- **Description:** A poem with heavy use of repetition, simple vocabulary, and strict meter (e.g., 'The cat sat on the mat, the rat ran past the cat').
- **Why it fails:** Low burstiness and high repetition trigger Signal C, driving the score toward AI, despite being human-written."
- **Mitigation:** Add a pre-processor that detects poetic structure (rhyme/meter) and down-weights the repetition signal for texts under 200 words.

### Edge Case 2: AI-Refined Human Draft
- **Description:** A human writes a rough outline, then uses a grammar tool (e.g., Grammarly) or paraphrasing AI to polish the text.
- **Why it fails:** The final output shows mixed perplexity; Signal A sees low perplexity (AI), Signal B shows high burstiness (Human), resulting in a 0.65 score (Uncertain) causing repeated false positives.
- **Mitigation:** Implement a 'semantic coherence' delta metric comparing adjacent sentences; if coherence is flat but burstiness is high, shift toward 'Human'.

### Edge Case 3: Technical Documentation / Legal Jargon
- **Description:** A terms-of-service document with standardized clauses, low lexical diversity, and formal structure.
- **Why it fails:** The text naturally resembles AI training data (low perplexity, low burstiness), generating a false 'Likely AI' label.
- **Mitigation:** Whitelist common domain templates (legal/medical) by matching against a database of known boilerplate; set a domain-specific threshold offset.

---

## 6. Next Steps / Action Items
- [ ] Calibrate thresholds using a held-out validation set.
- [ ] Write integration tests for the combination logic.
- [ ] Design UI mockups for the three label variants.
- [ ] Build the internal reviewer dashboard.
- [ ] Create a logging pipeline for appeals and edge-case collection.

---
## 7. Architecture
![Local Image](User Client Submission-2026-06-26-034849.png)

The system processes incoming data through two distinct, decoupled pipelines to ensure consistent classification and subsequent auditing. The Submission Flow sequentially evaluates raw content through a chain of individual NLP metrics before writing a final, temperature-calibrated visibility label to a persistent audit log. Conversely, the Appeal Flow acts as a state-management override, allowing creators to submit mitigation requests that safely update the database record and append justification text to the original log entry without triggering re-classification routines.

## AI Tool Plan

This section outlines how LLM-based AI tools will be leveraged to accelerate development across the three core implementation milestones, including the specific context provided, the generation prompts, and the verification strategies.

---

### Milestone 3 (M3): Submission Endpoint + First Signal

* **Context Provided to AI:** 
  * The complete **Detection Signals** specification section.
    * The system architecture/data flow diagram.
* **Generation Prompt Objective:** 
  * Generate a foundational Flask application skeleton containing the primary submission endpoint.
    * Implement the first concrete signal function as detailed in the specification.
* **Verification Strategy:** 
  * Isolate the generated signal function and run standalone unit tests using a small, curated set of sample inputs (both expected AI and expected human text) to confirm deterministic behavior before integration into the routing endpoint.

---

### Milestone 4 (M4): Second Signal + Confidence Scoring

* **Context Provided to AI:**
    * The **Detection Signals** specification section.
    * The **Uncertainty Representation** specification section.
    * The updated system architecture diagram.
* **Generation Prompt Objective:**
    * Generate the second signal function based on the specification criteria.
    * Implement the overarching confidence scoring logic that aggregates both signals and factors in uncertainty metrics.
* **Verification Strategy:**
    * Execute differential testing using known adversarial datasets. Verify that the final confidence scores vary meaningfully and predictably between clearly AI-generated text and clearly human-authored text.

---

### Milestone 5 (M5): Production Layer

* **Context Provided to AI:**
    * The **Label Variants** specification section.
    * The **Appeals Workflow** specification section.
    * The end-to-end production state diagram.
* **Generation Prompt Objective:**
    * Generate the conditional logic for applying distinct label variants based on scoring thresholds.
    * Implement the `/appeal` REST endpoint and its corresponding state-mutation logic.
* **Verification Strategy:**
    * Perform end-to-end functional testing to ensure all three label variants are reachable via extreme scoring inputs, and execute a mock lifecycle test to verify that a valid appeal updates the submission status correctly in the persistence layer.


