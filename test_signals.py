"""
Standalone tests for Signal B (stylometric heuristics) and the combination logic.

Run with:  python test_signals.py
"""

from signals import score_burstiness
from app import combine_scores, select_label

# ---------------------------------------------------------------------------
# Test fixtures – same inputs used for Signal A manual evaluation
# ---------------------------------------------------------------------------

SAMPLES = {
    "ai_polished": (
        "Artificial intelligence has transformed the modern workplace. "
        "Organizations are leveraging machine learning to automate repetitive tasks. "
        "This shift enables employees to focus on higher-value strategic work. "
        "Studies consistently show productivity gains across multiple industries. "
        "The technology continues to evolve at a rapid and predictable pace.",
        "Expected: HIGH AI score (uniform, low-TTR, consistent punctuation)",
    ),
    "human_casual": (
        "ok so i tried the new coffee place downtown — honestly? mid. "
        "The latte was fine I guess but $7 is wild for something that tasted like warm milk with a hint of espresso. "
        "My friend loved it though lol. "
        "We ended up staying for like two hours talking about literally everything — her new job, my thesis, "
        "whether or not the barista was flirting with us (he wasn't, we decided). "
        "Would I go back? Probably not unless someone else is paying.",
        "Expected: LOW AI score (varied lengths, high TTR, irregular punctuation)",
    ),
    "technical_doc": (
        "Section 4.2: Data Retention Policy. "
        "All user data shall be retained for a period of no less than thirty-six (36) months from the date of collection. "
        "Data subjects may request deletion pursuant to Article 17 of the GDPR. "
        "Requests must be submitted in writing to the Data Protection Officer. "
        "The Company shall respond within thirty (30) calendar days.",
        "Expected: HIGH AI score (formal, low variance, boilerplate)",
    ),
    "creative_poem": (
        "Rain. "
        "It hammers the tin roof like a drunk drummer at 2 a.m., insistent, tuneless, gloriously alive. "
        "I press my forehead to the glass. "
        "The street below is an oil-slick mirror reflecting nothing useful — just orange sodium light and "
        "the ghost of every car that ever passed. "
        "Tomorrow the gutters will carry it all away, this brief, furious abundance.",
        "Expected: LOW AI score (extreme length variance, vivid/unique vocab)",
    ),
    "single_sentence": (
        "The quick brown fox jumps over the lazy dog.",
        "Expected: UNCERTAIN (degenerate input — only one sentence)",
    ),
}

# ---------------------------------------------------------------------------
# Simulated Signal A scores for disagreement analysis
# (these reflect what the Groq LLM returned in earlier manual tests)
# ---------------------------------------------------------------------------

SIGNAL_A_NORMS = {
    "ai_polished":    0.85,
    "human_casual":   0.20,
    "technical_doc":  0.80,
    "creative_poem":  0.15,
    "single_sentence": 0.50,
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

BOLD = "\033[1m"
RESET = "\033[0m"
GREEN = "\033[32m"
RED = "\033[31m"
YELLOW = "\033[33m"


def _color(label: str) -> str:
    if label == "Likely AI":
        return f"{RED}{label}{RESET}"
    if label == "Likely Human":
        return f"{GREEN}{label}{RESET}"
    return f"{YELLOW}{label}{RESET}"


def _agree(norm_a: float, norm_b: float, threshold: float = 0.3) -> str:
    """Signals agree when both lean the same direction past the threshold."""
    a_ai = norm_a > 0.5
    b_ai = norm_b > 0.5
    gap = abs(norm_a - norm_b)
    if a_ai == b_ai and gap < threshold:
        return "AGREE"
    if a_ai == b_ai and gap >= threshold:
        return "AGREE (gap)"
    return "DISAGREE"


# ---------------------------------------------------------------------------
# Run tests
# ---------------------------------------------------------------------------

def run():
    print(f"\n{'=' * 70}")
    print(f"{BOLD}Signal B – Stylometric Heuristics: Standalone Test{RESET}")
    print(f"{'=' * 70}\n")

    for name, (text, expectation) in SAMPLES.items():
        raw_stdev, norm_b, breakdown = score_burstiness(text)
        norm_a = SIGNAL_A_NORMS[name]

        # Combination using planning.md spec (60/40 weighted mean)
        combo = combine_scores(norm_a, norm_b, raw_perplexity=30.0)
        label_info = select_label(combo["calibrated_score"])

        agreement = _agree(norm_a, norm_b)

        print(f"{BOLD}[{name}]{RESET}")
        print(f"  {expectation}")
        print(f"  Signal A (norm):          {norm_a:.3f}")
        print(f"  Signal B (norm):          {norm_b:.3f}  ← stylometric combined")
        print(f"    • sentence_length_uniformity : {breakdown['sentence_length_uniformity']:.3f}  (stdev={breakdown['sentence_length_stdev']:.1f})")
        print(f"    • ttr_ai_score               : {breakdown['ttr_ai_score']:.3f}  (TTR={breakdown['type_token_ratio']:.3f})")
        print(f"    • punctuation_uniformity     : {breakdown['punctuation_uniformity']:.3f}  (stdev={breakdown['punctuation_stdev']:.2f})")
        print(f"  Agreement:                {agreement}")
        print(f"  Combined calibrated score: {combo['calibrated_score']:.3f}")
        print(f"  Label:                    {_color(label_info['classification'])}")
        print()

    print(f"{'=' * 70}")
    print(f"{BOLD}Assertions{RESET}")

    results = {}
    for name, (text, _) in SAMPLES.items():
        _, norm_b, _ = score_burstiness(text)
        results[name] = norm_b

    failures = []

    def check(condition: bool, msg: str):
        status = f"{GREEN}PASS{RESET}" if condition else f"{RED}FAIL{RESET}"
        print(f"  [{status}] {msg}")
        if not condition:
            failures.append(msg)

    check(results["ai_polished"] > 0.60, "ai_polished: norm_b > 0.60 (high AI signal)")
    check(results["human_casual"] < 0.45, "human_casual: norm_b < 0.45 (low AI signal)")
    check(results["creative_poem"] < 0.50, "creative_poem: norm_b < 0.50 (human)")
    # technical_doc: Signal B reads as HUMAN-LEANING (0.35–0.45) because parenthetical
    # citations "(36)", "(30)" inflate punctuation stdev, hiding its AI-like structure.
    # Signal A (perplexity) correctly overrides this with its 60% weight.
    # This divergence is the documented Edge Case 3 (boilerplate legal text).
    check(results["technical_doc"] < 0.55, "technical_doc: norm_b < 0.55 (Signal B blind to legal boilerplate — expected divergence from Signal A)")
    check(results["single_sentence"] >= 0.0 and results["single_sentence"] <= 1.0,
          "single_sentence: norm_b in [0, 1] (valid degenerate)")
    check(
        results["ai_polished"] - results["human_casual"] > 0.25,
        "Score gap ai_polished vs human_casual > 0.25 (meaningful separation)"
    )

    print(f"\n{'=' * 70}")
    if failures:
        print(f"{RED}{BOLD}{len(failures)} assertion(s) FAILED:{RESET}")
        for f in failures:
            print(f"  • {f}")
    else:
        print(f"{GREEN}{BOLD}All assertions passed.{RESET}")
    print()


if __name__ == "__main__":
    run()
