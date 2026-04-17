"""
analyze_results.py
==================
Statistical analysis of the GSM8K adversarial cooperation experiment.

Reads:  results.csv  (produced by run_experiment.py)

Outputs:
  • Accuracy per condition with Wilson 95% confidence intervals
  • McNemar's test: adversarial vs. self-consistency (pre-registered)
  • McNemar's test: adversarial vs. greedy (diagnostic)
  • Confusion category breakdown
  • Answer-change rate and quality in adversarial condition
  • Plain-English verdict against pre-registered threshold
  • analysis_report.txt — saved copy of full output

Usage:
    python analyze_results.py
"""

import sys
from pathlib import Path
from scipy.stats import chi2 as chi2_dist
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

# ── Configuration ─────────────────────────────────────────────────────────────
RESULTS_FILE       = "results.csv"
REPORT_FILE        = "analysis_report.txt"
SIGNIFICANCE_LEVEL = 0.05
MIN_ACCURACY_DELTA = 0.05
# ─────────────────────────────────────────────────────────────────────────────


def _fatal(message: str) -> None:
    print(f"\n[ERROR] {message}\n")
    sys.exit(1)


def wilson_ci(correct: int, total: int, alpha: float = 0.05) -> tuple[float, float]:
    if total == 0:
        return (0.0, 0.0)
    lo, hi = proportion_confint(correct, total, alpha=alpha, method="wilson")
    return float(lo), float(hi)


def mcnemar_test(
    correct_a: pd.Series, correct_b: pd.Series
) -> tuple[float, float, int, int]:
    b01 = int(((correct_a == 0) & (correct_b == 1)).sum())
    b10 = int(((correct_a == 1) & (correct_b == 0)).sum())
    n_discordant = b01 + b10
    if n_discordant == 0:
        return 0.0, 1.0, b01, b10
    chi2_stat = (abs(b01 - b10) - 1) ** 2 / n_discordant
    p_value = float(1 - chi2_dist.cdf(chi2_stat, df=1))
    return chi2_stat, p_value, b01, b10


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def signed_pct(value: float) -> str:
    sign = "+" if value >= 0 else ""
    return f"{sign}{pct(value)}"


def fmt_ci(lo: float, hi: float) -> str:
    return f"[{pct(lo)}, {pct(hi)}]"


def section(title: str) -> str:
    return f"\n{'─' * 65}\n  {title}\n{'─' * 65}"


def main() -> None:
    lines = []

    def out(text: str = "") -> None:
        print(text)
        lines.append(text)

    out("=" * 65)
    out("  GSM8K Adversarial Cooperation — Analysis Report")
    out("=" * 65)

    results_path = Path(RESULTS_FILE)
    if not results_path.exists():
        _fatal(
            f"Results file '{RESULTS_FILE}' not found.\n"
            "       Run python run_experiment.py first."
        )

    try:
        df = pd.read_csv(results_path, dtype=str)
    except Exception as exc:
        _fatal(f"Could not read {RESULTS_FILE}: {exc}")

    required_columns = {
        "problem_id", "ground_truth",
        "greedy_correct", "sc_correct", "adv_correct", "adv_answer_changed",
    }
    missing = required_columns - set(df.columns)
    if missing:
        _fatal(
            f"Results file is missing columns: {missing}\n"
            "       Delete results.csv and re-run run_experiment.py."
        )

    for col in ["greedy_correct", "sc_correct", "adv_correct", "adv_answer_changed"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    n_total = len(df)
    if n_total == 0:
        _fatal("Results file is empty. Run the experiment first.")

    # ── 1. Data quality ───────────────────────────────────────────────────────
    out(section("1. DATA QUALITY"))
    greedy_failed = (df["greedy_answer"] == "FAILED").sum()
    sc_failed     = (df["sc_answer"]     == "FAILED").sum()
    adv_failed    = (df["adv_answer"]    == "FAILED").sum()

    out(f"  Total problems evaluated:     {n_total}")
    out(f"  Greedy extraction failures:   {greedy_failed} ({pct(greedy_failed/n_total)})")
    out(f"  SC extraction failures:       {sc_failed} ({pct(sc_failed/n_total)})")
    out(f"  ADV extraction failures:      {adv_failed} ({pct(adv_failed/n_total)})")

    if greedy_failed / n_total > 0.10:
        out(
            "\n  [WARN] >10% greedy extraction failures. The model may not be following "
            "the '#### number' format reliably. Results may be understated."
        )
    if adv_failed / n_total > 0.10:
        out(
            "\n  [WARN] >10% ADV extraction failures. Check the adv_transcript column "
            "in results.csv for patterns."
        )

    # ── 2. Accuracy ───────────────────────────────────────────────────────────
    out(section("2. ACCURACY PER CONDITION"))

    greedy_correct = int(df["greedy_correct"].sum())
    sc_correct     = int(df["sc_correct"].sum())
    adv_correct    = int(df["adv_correct"].sum())

    greedy_acc = greedy_correct / n_total
    sc_acc     = sc_correct     / n_total
    adv_acc    = adv_correct    / n_total

    greedy_lo, greedy_hi = wilson_ci(greedy_correct, n_total)
    sc_lo,     sc_hi     = wilson_ci(sc_correct,     n_total)
    adv_lo,    adv_hi    = wilson_ci(adv_correct,    n_total)

    out(f"\n  Condition               Accuracy   95% Wilson CI         n correct")
    out(f"  {'─'*60}")
    out(f"  Greedy (baseline)       {pct(greedy_acc):<10} {fmt_ci(greedy_lo, greedy_hi):<22} {greedy_correct}/{n_total}")
    out(f"  Self-Consistency (SC)   {pct(sc_acc):<10} {fmt_ci(sc_lo, sc_hi):<22} {sc_correct}/{n_total}")
    out(f"  Adversarial (ADV)       {pct(adv_acc):<10} {fmt_ci(adv_lo, adv_hi):<22} {adv_correct}/{n_total}")

    adv_vs_sc     = adv_acc - sc_acc
    adv_vs_greedy = adv_acc - greedy_acc
    sc_vs_greedy  = sc_acc  - greedy_acc

    out(f"\n  Delta (ADV − SC):       {signed_pct(adv_vs_sc):>8}")
    out(f"  Delta (ADV − Greedy):   {signed_pct(adv_vs_greedy):>8}")
    out(f"  Delta (SC  − Greedy):   {signed_pct(sc_vs_greedy):>8}")

    # ── 3. McNemar's tests ────────────────────────────────────────────────────
    out(section("3. MCNEMAR'S TEST (paired significance)"))

    chi2_adv_sc, p_adv_sc, b01_adv_sc, b10_adv_sc = mcnemar_test(
        df["sc_correct"], df["adv_correct"]
    )
    chi2_adv_gr, p_adv_gr, b01_adv_gr, b10_adv_gr = mcnemar_test(
        df["greedy_correct"], df["adv_correct"]
    )
    chi2_sc_gr, p_sc_gr, b01_sc_gr, b10_sc_gr = mcnemar_test(
        df["greedy_correct"], df["sc_correct"]
    )

    out(f"\n  ── PRIMARY: ADV vs. Self-Consistency (pre-registered) ──")
    out(f"  SC correct, ADV wrong:   {b10_adv_sc:>4}  (SC wins)")
    out(f"  SC wrong, ADV correct:   {b01_adv_sc:>4}  (ADV wins)")
    out(f"  Chi² (continuity):       {chi2_adv_sc:.4f}")
    out(f"  p-value:                 {p_adv_sc:.4f}")
    out(f"  Significant at α=0.05:   {'YES' if p_adv_sc < SIGNIFICANCE_LEVEL else 'NO'}")

    out(f"\n  ── DIAGNOSTIC: ADV vs. Greedy ──")
    out(f"  Greedy correct, ADV wrong: {b10_adv_gr:>4}  (Greedy wins)")
    out(f"  Greedy wrong, ADV correct: {b01_adv_gr:>4}  (ADV wins)")
    out(f"  p-value:                   {p_adv_gr:.4f}")

    out(f"\n  ── DIAGNOSTIC: SC vs. Greedy ──")
    out(f"  Greedy correct, SC wrong:  {b10_sc_gr:>4}  (Greedy wins)")
    out(f"  Greedy wrong, SC correct:  {b01_sc_gr:>4}  (SC wins)")
    out(f"  p-value:                   {p_sc_gr:.4f}")

    # ── 4. Confusion categories ───────────────────────────────────────────────
    out(section("4. CONFUSION CATEGORIES (ADV vs. SC)"))

    both_correct = int(((df["sc_correct"] == 1) & (df["adv_correct"] == 1)).sum())
    both_wrong   = int(((df["sc_correct"] == 0) & (df["adv_correct"] == 0)).sum())
    sc_wins      = int(((df["sc_correct"] == 1) & (df["adv_correct"] == 0)).sum())
    adv_wins     = int(((df["sc_correct"] == 0) & (df["adv_correct"] == 1)).sum())

    out(f"\n  Both correct:              {both_correct:>4}  ({pct(both_correct/n_total)})")
    out(f"  Both wrong:                {both_wrong:>4}  ({pct(both_wrong/n_total)})")
    out(f"  SC correct, ADV wrong:     {sc_wins:>4}  ({pct(sc_wins/n_total)})  ← SC wins")
    out(f"  SC wrong, ADV correct:     {adv_wins:>4}  ({pct(adv_wins/n_total)})  ← ADV wins")
    out(f"\n  Net discordant advantage:  {adv_wins - sc_wins:>+4}  problems in ADV's favor")

    # ── 5. Debate dynamics ────────────────────────────────────────────────────
    out(section("5. ADVERSARIAL DEBATE DYNAMICS"))

    n_changed   = int(df["adv_answer_changed"].sum())
    change_rate = n_changed / n_total

    changed_mask      = df["adv_answer_changed"] == 1
    n_changed_correct = int(df.loc[changed_mask, "adv_correct"].sum())
    change_helped     = n_changed_correct / n_changed if n_changed > 0 else float("nan")

    out(f"\n  Problems where ADV changed answer:    {n_changed}/{n_total} ({pct(change_rate)})")
    if n_changed > 0:
        out(f"  Of those, ADV ended up correct:       {n_changed_correct}/{n_changed} ({pct(change_helped)})")
        if change_rate < 0.05:
            out(
                "\n  [NOTE] Very low answer-change rate (<5%). Model A may be ignoring "
                "critiques — a known failure mode at small model scales."
            )
        elif change_helped > 0.5:
            out(
                "\n  [NOTE] When Model A changed its answer, it was correct more than "
                "half the time. The critique is providing useful signal."
            )
    else:
        out(
            "\n  [NOTE] Model A never changed its answer. The debate produced no "
            "behavioral revision. Strong signal that this model scale may be too "
            "rigid for adversarial cooperation to function."
        )

    # ── 6. Verdict ────────────────────────────────────────────────────────────
    out(section("6. PRE-REGISTERED VERDICT"))

    effect_passes = adv_vs_sc >= MIN_ACCURACY_DELTA
    sig_passes    = p_adv_sc  <  SIGNIFICANCE_LEVEL

    out(f"\n  Pre-registered threshold:  ADV − SC ≥ {pct(MIN_ACCURACY_DELTA)}, p < {SIGNIFICANCE_LEVEL}")
    out(f"  Observed:                  ADV − SC = {pct(adv_vs_sc)}, p = {p_adv_sc:.4f}")
    out()

    if effect_passes and sig_passes:
        verdict = "PASS"
        explanation = (
            f"The adversarial condition beat self-consistency by {pct(adv_vs_sc)} "
            f"(≥ 5pp threshold) at p = {p_adv_sc:.4f} (< 0.05). The emergence signal "
            "is real under these conditions. Recommended next step: proceed to "
            "Grokfast + QLoRA integration and the arXiv draft."
        )
    elif effect_passes and not sig_passes:
        verdict = "INCONCLUSIVE"
        explanation = (
            f"The accuracy gap ({pct(adv_vs_sc)}) meets the effect-size threshold "
            f"but is not statistically significant (p = {p_adv_sc:.4f}). "
            "Options: (a) run more problems to increase statistical power, "
            "(b) treat as a weak positive and test heterogeneous models to see if "
            "the signal strengthens."
        )
    elif adv_vs_sc < 0:
        verdict = "FAIL (ADV HURTS)"
        explanation = (
            f"The adversarial condition performed WORSE than self-consistency by "
            f"{pct(abs(adv_vs_sc))} (p = {p_adv_sc:.4f}). The debate framework is "
            "actively harming accuracy at this scale. Pre-registered fail condition met. "
            "Pivot immediately to heterogeneous models (Qwen 1.5B + Phi-2 or Gemma 2B). "
            "Do not rationalize this result."
        )
    elif sig_passes:
        verdict = "INCONCLUSIVE"
        explanation = (
            f"Statistically significant (p = {p_adv_sc:.4f}) but effect size "
            f"({pct(adv_vs_sc)}) is below the pre-registered 5pp threshold. "
            "A real but small effect exists. Recommended: pivot to heterogeneous "
            "models before any infrastructure investment."
        )
    else:
        verdict = "FAIL"
        explanation = (
            f"ADV did not beat SC by the required 5pp margin "
            f"(observed: {pct(adv_vs_sc)}, p = {p_adv_sc:.4f}). "
            "Pre-registered fail condition met. "
            "Pivot to heterogeneous models (Qwen 1.5B + Phi-2 or Gemma 2B). "
            "Do not rationalize this result."
        )

    out(f"  ╔══════════════════════════════════╗")
    out(f"  ║  VERDICT: {verdict:<24}║")
    out(f"  ╚══════════════════════════════════╝")
    out()
    out(f"  {explanation}")
    out()

    report_path = Path(REPORT_FILE)
    try:
        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        out(f"  Report saved to: {report_path.resolve()}")
    except Exception as exc:
        out(f"  [WARN] Could not save report: {exc}")

    out("=" * 65)


if __name__ == "__main__":
    main()
