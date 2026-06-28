"""
End-to-end tests for:
  1. Transparency label variants — all three must be reachable from /submit
  2. POST /appeal lifecycle — status update, audit log persistence, confirmation

Uses Flask's built-in test client; no server process required.
Signal A (Groq) is patched so tests are fast and deterministic.
"""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("GROQ_API_KEY", "test-key")

import app as app_module
from app import app, select_label, _find_submission


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_perplexity_patch(raw_perplexity: float, ai_probability: float):
    """Return a mock for score_perplexity that yields deterministic values."""
    import math
    LAMBDA = 0.08
    norm_from_perp = max(0.0, min(1.0, math.exp(-LAMBDA * (raw_perplexity - 1.0))))
    norm_a = round((norm_from_perp + ai_probability) / 2.0, 4)
    assessment = {
        "perplexity_estimate": raw_perplexity,
        "ai_probability": round(ai_probability, 4),
        "predictability_indicators": [],
        "unpredictability_indicators": [],
        "reasoning": "mocked",
    }
    return (raw_perplexity, norm_a, assessment)


# ---------------------------------------------------------------------------
# Test suite
# ---------------------------------------------------------------------------

class TestLabelVariants(unittest.TestCase):
    """Unit tests for select_label — all three variants, boundary values."""

    def test_likely_human_low(self):
        r = select_label(0.10)
        self.assertEqual(r["classification"], "Likely Human")
        self.assertIn("✅", r["label"])
        self.assertIn("90%", r["label"])

    def test_likely_human_boundary(self):
        r = select_label(0.40)
        self.assertEqual(r["classification"], "Likely Human")

    def test_uncertain_just_above_lower(self):
        r = select_label(0.41)
        self.assertEqual(r["classification"], "Uncertain")
        self.assertIn("❓", r["label"])

    def test_uncertain_midpoint(self):
        r = select_label(0.55)
        self.assertEqual(r["classification"], "Uncertain")
        self.assertIn("55%", r["label"])

    def test_uncertain_boundary(self):
        r = select_label(0.75)
        self.assertEqual(r["classification"], "Uncertain")

    def test_likely_ai_just_above(self):
        r = select_label(0.76)
        self.assertEqual(r["classification"], "Likely AI")
        self.assertIn("⚠️", r["label"])

    def test_likely_ai_high(self):
        r = select_label(0.92)
        self.assertEqual(r["classification"], "Likely AI")
        self.assertIn("92%", r["label"])

    def test_all_three_labels_distinct(self):
        labels = {select_label(s)["classification"] for s in (0.10, 0.55, 0.92)}
        self.assertEqual(labels, {"Likely Human", "Uncertain", "Likely AI"})


class TestSubmitEndpoint(unittest.TestCase):
    """
    Integration tests for POST /submit.
    Patches score_perplexity so Groq is never called.
    Verifies all three label variants are reachable via different inputs.
    """

    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False)
        self.tmp.close()
        app_module.AUDIT_LOG_PATH = __import__("pathlib").Path(self.tmp.name)
        app_module.audit_log.clear()
        app_module.limiter.reset()
        self.client = app.test_client()

    def tearDown(self):
        os.unlink(self.tmp.name)
        app_module.audit_log.clear()
        app_module.limiter.reset()

    def _submit(self, raw_perplexity, ai_probability, text="sample text."):
        mock_return = _make_perplexity_patch(raw_perplexity, ai_probability)
        with patch("app.score_perplexity", return_value=mock_return):
            return self.client.post(
                "/submit",
                json={"text": text, "creator_id": "tester"},
            )

    # -- Likely Human ---------------------------------------------------------

    def test_submit_produces_likely_human(self):
        # High perplexity + low ai_probability → Signal A near 0.1
        # Text with high variance → Signal B near 0.2
        # Combined calibrated score should be ≤ 0.40
        resp = self._submit(
            raw_perplexity=120.0,
            ai_probability=0.05,
            text=(
                "ok so yesterday was WILD. I spilled an entire coffee on my laptop "
                "— like the whole thing?? Spent three hours at the repair shop. "
                "The guy there was hilarious though, kept calling it 'liquid courage'. "
                "Anyway, it's fine now I think. Fingers crossed lol."
            ),
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["classification"], "Likely Human")
        self.assertIn("✅", data["label"])
        self.assertIn("content_id", data)

    # -- Likely AI ------------------------------------------------------------

    def test_submit_produces_likely_ai(self):
        # Low perplexity + high ai_probability → Signal A near 0.9
        # Uniform text → Signal B near 0.85
        # Combined calibrated score should be > 0.75
        resp = self._submit(
            raw_perplexity=3.0,
            ai_probability=0.95,
            text=(
                "Artificial intelligence is transforming industries worldwide. "
                "Organizations are adopting machine learning to improve efficiency. "
                "This technology enables data-driven decision making at scale. "
                "Companies that leverage AI gain a significant competitive advantage."
            ),
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["classification"], "Likely AI")
        self.assertIn("⚠️", data["label"])

    # -- Uncertain ------------------------------------------------------------

    def test_submit_produces_uncertain(self):
        # rp=12 → norm_from_perp≈0.41; ap=0.68 → norm_a≈0.55
        # Mixed text → Signal B near 0.5; combined calibrated score lands in (0.40, 0.75]
        resp = self._submit(
            raw_perplexity=12.0,
            ai_probability=0.68,
            text=(
                "The report highlights several key findings. Notably, user engagement "
                "dropped by 12% last quarter — which was unexpected given the product launch. "
                "That said, retention metrics held steady. We're still analyzing the data."
            ),
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["classification"], "Uncertain")
        self.assertIn("❓", data["label"])

    # -- All three reachable in one run ---------------------------------------

    def test_all_three_variants_reachable(self):
        configs = [
            (120.0, 0.05, "Likely Human",
             "Yesterday I completely forgot my own phone number, which is embarrassing honestly."),
            (3.0, 0.95, "Likely AI",
             "AI drives efficiency. Companies adopt AI for competitive advantage. AI transforms operations."),
            (12.0, 0.68, "Uncertain",
             "The quarterly results show mixed signals. Revenue grew but margins declined slightly."),
        ]
        seen = set()
        for raw_p, ai_prob, expected_class, text in configs:
            resp = self._submit(raw_p, ai_prob, text)
            self.assertEqual(resp.status_code, 200)
            data = resp.get_json()
            seen.add(data["classification"])
        self.assertEqual(seen, {"Likely Human", "Uncertain", "Likely AI"},
                         "Not all three label variants were reached")

    # -- Audit log written correctly ------------------------------------------

    def test_submit_writes_audit_log(self):
        resp = self._submit(3.0, 0.95)
        content_id = resp.get_json()["content_id"]

        lines = [l for l in __import__("pathlib").Path(self.tmp.name).read_text().splitlines() if l.strip()]
        self.assertEqual(len(lines), 1)

        entry = json.loads(lines[0])
        self.assertEqual(entry["event"], "submission")
        self.assertEqual(entry["content_id"], content_id)
        self.assertIn("signal_1", entry)
        self.assertIn("signal_2", entry)
        self.assertIn("scores", entry)
        self.assertIn("classification", entry)

    # -- Validation -----------------------------------------------------------

    def test_submit_rejects_missing_text(self):
        resp = self.client.post("/submit", json={"creator_id": "x"})
        self.assertEqual(resp.status_code, 400)

    def test_submit_rejects_empty_text(self):
        resp = self.client.post("/submit", json={"text": "   "})
        self.assertEqual(resp.status_code, 422)


class TestAppealEndpoint(unittest.TestCase):
    """
    End-to-end lifecycle test for POST /appeal.

    Lifecycle:
      1. POST /submit  →  get content_id
      2. POST /appeal  →  confirm status, priority, audit entry
      3. Verify appeal is persisted in audit_log.jsonl
      4. Verify _find_submission still resolves the original after restart
         (simulated by clearing in-memory list and re-running lookup)
    """

    def setUp(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".jsonl", delete=False)
        self.tmp.close()
        app_module.AUDIT_LOG_PATH = __import__("pathlib").Path(self.tmp.name)
        app_module.audit_log.clear()
        app_module.appeals.clear()
        app_module.limiter.reset()
        self.client = app.test_client()

    def tearDown(self):
        os.unlink(self.tmp.name)
        app_module.audit_log.clear()
        app_module.appeals.clear()

    def _submit_and_get_id(self, raw_perplexity=3.0, ai_probability=0.95, text="AI text."):
        mock_return = _make_perplexity_patch(raw_perplexity, ai_probability)
        with patch("app.score_perplexity", return_value=mock_return):
            resp = self.client.post("/submit", json={"text": text, "creator_id": "creator-1"})
        self.assertEqual(resp.status_code, 200)
        return resp.get_json()["content_id"]

    def test_appeal_accepted_and_confirmed(self):
        content_id = self._submit_and_get_id()
        resp = self.client.post("/appeal", json={
            "content_id": content_id,
            "creator_reasoning": "I wrote this myself, it's my own work.",
        })
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["content_id"], content_id)
        self.assertEqual(data["status"], "under_review")
        self.assertIn("appeal_id", data)
        self.assertIn("Appeal received", data["message"])

    def test_appeal_persisted_to_audit_log(self):
        content_id = self._submit_and_get_id()
        self.client.post("/appeal", json={
            "content_id": content_id,
            "creator_reasoning": "This is my original writing.",
        })
        lines = [l for l in __import__("pathlib").Path(self.tmp.name).read_text().splitlines() if l.strip()]
        # Two entries: one submission, one appeal
        self.assertEqual(len(lines), 2)
        appeal_entry = json.loads(lines[1])
        self.assertEqual(appeal_entry["event"], "appeal")
        self.assertEqual(appeal_entry["content_id"], content_id)
        self.assertEqual(appeal_entry["status"], "under_review")
        self.assertIn("appeal_reasoning", appeal_entry)
        self.assertIn("original_score", appeal_entry)
        self.assertIn("original_classification", appeal_entry)
        self.assertIn("priority", appeal_entry)

    def test_appeal_priority_high_for_uncertain_score(self):
        # Score in Uncertain band (0.40–0.75) → priority = "high"
        content_id = self._submit_and_get_id(raw_perplexity=25.0, ai_probability=0.55)
        resp = self.client.post("/appeal", json={
            "content_id": content_id,
            "creator_reasoning": "Uncertain zone — should be high priority.",
        })
        self.assertEqual(resp.get_json()["priority"], "high")

    def test_appeal_priority_standard_for_ai_score(self):
        # Score > 0.75 (Likely AI) → priority = "standard"
        content_id = self._submit_and_get_id(raw_perplexity=3.0, ai_probability=0.95)
        resp = self.client.post("/appeal", json={
            "content_id": content_id,
            "creator_reasoning": "Flagged as AI but I wrote it.",
        })
        self.assertEqual(resp.get_json()["priority"], "standard")

    def test_appeal_lookup_works_after_memory_cleared(self):
        """
        Simulates a server restart: clear in-memory audit_log, then appeal.
        _find_submission must fall back to scanning audit_log.jsonl.
        """
        content_id = self._submit_and_get_id()
        app_module.audit_log.clear()   # simulate restart

        resp = self.client.post("/appeal", json={
            "content_id": content_id,
            "creator_reasoning": "Found via file scan after memory cleared.",
        })
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.get_json()["status"], "under_review")

    def test_appeal_updates_original_submission_status(self):
        content_id = self._submit_and_get_id()
        self.client.post("/appeal", json={
            "content_id": content_id,
            "creator_reasoning": "I wrote this.",
        })
        lines = [l for l in __import__("pathlib").Path(self.tmp.name).read_text().splitlines() if l.strip()]
        submission_entry = json.loads(lines[0])
        self.assertEqual(submission_entry["event"], "submission")
        self.assertEqual(submission_entry["status"], "under_review")

    def test_appeal_unknown_content_id_returns_404(self):
        resp = self.client.post("/appeal", json={
            "content_id": "00000000-0000-0000-0000-000000000000",
            "creator_reasoning": "This ID does not exist.",
        })
        self.assertEqual(resp.status_code, 404)

    def test_appeal_missing_fields_returns_400(self):
        resp = self.client.post("/appeal", json={"content_id": "abc"})
        self.assertEqual(resp.status_code, 400)

    def test_appeal_empty_reasoning_returns_422(self):
        content_id = self._submit_and_get_id()
        resp = self.client.post("/appeal", json={
            "content_id": content_id,
            "creator_reasoning": "   ",
        })
        self.assertEqual(resp.status_code, 422)


if __name__ == "__main__":
    unittest.main(verbosity=2)
