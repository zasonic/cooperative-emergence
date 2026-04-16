"""
run_experiment.py
=================
GSM8K adversarial cooperation experiment — main runner.

Conditions:
  1. Greedy           — single model, temperature=0, one shot
  2. Self-Consistency — 5 samples at temperature=0.7, majority vote
  3. Adversarial      — Model A proposes → Model B critiques → Model A revises

Output:
  results.csv — one row per problem, written after each problem (crash-safe)

Resume behavior:
  If results.csv already exists, completed problems are skipped automatically.

Usage:
  python run_experiment.py
"""

import csv
import re
import sys
import time
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from openai import OpenAI, APIConnectionError, APITimeoutError
from tqdm import tqdm

# ── Configuration — edit these if needed ──────────────────────────────────────
LM_STUDIO_URL   = "http://localhost:1234/v1"
LM_STUDIO_KEY   = "lm-studio"
MODEL_NAME      = "auto"       # "auto" = use first model LM Studio reports
N_PROBLEMS      = 300          # number of GSM8K test problems to evaluate
SC_SAMPLES      = 5            # self-consistency sample count
ADV_ROUNDS      = 3            # max adversarial debate rounds
REQUEST_TIMEOUT = 120          # seconds per individual request
MAX_RETRIES     = 3            # retries before marking a problem as failed
RESULTS_FILE    = "results.csv"
# ─────────────────────────────────────────────────────────────────────────────

CSV_COLUMNS = [
    "problem_id",
    "ground_truth",
    "greedy_answer",
    "greedy_correct",
    "sc_answer",
    "sc_correct",
    "adv_answer",
    "adv_correct",
    "adv_answer_changed",
    "adv_transcript",
]

PROPOSER_SYSTEM = (
    "You are a precise mathematical problem solver. "
    "Work through problems step by step, checking each calculation carefully. "
    "Always end your response with '#### <number>' where <number> is your final "
    "numerical answer and nothing else — no units, no explanation after the ####."
)

CRITIC_SYSTEM = (
    "You are a rigorous mathematical reviewer. Your job is to find errors in "
    "proposed solutions — arithmetic mistakes, wrong formulas, missing steps, "
    "or faulty reasoning. Be specific: quote the exact step that is wrong and "
    "explain why. If the solution is fully correct, respond with exactly: "
    "'No errors found. The solution is correct.'"
)

SC_SYSTEM = (
    "You are a precise mathematical problem solver. "
    "Work through the problem step by step. "
    "Always end your response with '#### <number>' where <number> is your "
    "final numerical answer."
)


def make_client() -> OpenAI:
    return OpenAI(
        base_url=LM_STUDIO_URL,
        api_key=LM_STUDIO_KEY,
        timeout=REQUEST_TIMEOUT,
    )


def resolve_model_name(client: OpenAI) -> str:
    if MODEL_NAME != "auto":
        return MODEL_NAME
    try:
        models = list(client.models.list())
        if not models:
            _fatal(
                "LM Studio reports no loaded model. "
                "Open LM Studio → Local Server → load a model → Start Server."
            )
        name = models[0].id
        print(f"[INFO] Auto-detected model: {name}")
        return name
    except APIConnectionError:
        _fatal(
            "Cannot connect to LM Studio at http://localhost:1234. "
            "Make sure the server is running (Local Server tab → Start Server)."
        )


def _fatal(message: str) -> None:
    print(f"\n[ERROR] {message}\n")
    sys.exit(1)


def extract_answer(text: str) -> int | None:
    if not text:
        return None
    match = re.search(r"####\s*([\-]?\d[\d,]*(?:\.\d+)?)", text)
    if match:
        raw = match.group(1).replace(",", "")
        try:
            return int(round(float(raw)))
        except ValueError:
            pass
    all_numbers = re.findall(r"[\-]?\d[\d,]*(?:\.\d+)?", text)
    if all_numbers:
        raw = all_numbers[-1].replace(",", "")
        try:
            return int(round(float(raw)))
        except ValueError:
            pass
    return None


def majority_vote(answers: list[int | None]) -> int | None:
    valid = [a for a in answers if a is not None]
    if not valid:
        return None
    return Counter(valid).most_common(1)[0][0]


def call_model(
    client: OpenAI,
    model: str,
    messages: list[dict],
    temperature: float,
    max_tokens: int = 1024,
    problem_id: int = -1,
    label: str = "",
) -> str | None:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content
            return (content or "").strip()

        except APIConnectionError as exc:
            print(
                f"\n[WARN] Problem {problem_id} ({label}): "
                f"connection lost on attempt {attempt}/{MAX_RETRIES}. Detail: {exc}"
            )
            if attempt < MAX_RETRIES:
                wait = 2 ** attempt
                print(f"       Retrying in {wait}s ...")
                time.sleep(wait)
            else:
                print("       All retries exhausted. Marking as failed.")
                return None

        except APITimeoutError:
            print(
                f"\n[WARN] Problem {problem_id} ({label}): "
                f"request timed out after {REQUEST_TIMEOUT}s "
                f"(attempt {attempt}/{MAX_RETRIES})."
            )
            if attempt < MAX_RETRIES:
                wait = 2 ** attempt
                print(f"       Retrying in {wait}s ...")
                time.sleep(wait)
            else:
                print("       All retries exhausted. Marking as failed.")
                return None

        except Exception as exc:
            print(
                f"\n[WARN] Problem {problem_id} ({label}): "
                f"unexpected error: {exc}. Marking as failed."
            )
            return None

    return None


def run_greedy(client: OpenAI, model: str, problem: str, problem_id: int) -> int | None:
    messages = [
        {"role": "system", "content": PROPOSER_SYSTEM},
        {"role": "user", "content": f"Solve this math problem:\n\n{problem}"},
    ]
    response = call_model(client, model, messages, temperature=0.0,
                          problem_id=problem_id, label="greedy")
    return extract_answer(response) if response is not None else None


def run_self_consistency(
    client: OpenAI, model: str, problem: str, problem_id: int, n: int = SC_SAMPLES
) -> int | None:
    answers = []
    for i in range(n):
        messages = [
            {"role": "system", "content": SC_SYSTEM},
            {"role": "user", "content": f"Solve this math problem:\n\n{problem}"},
        ]
        response = call_model(client, model, messages, temperature=0.7,
                              problem_id=problem_id, label=f"sc_sample_{i+1}")
        answers.append(extract_answer(response) if response is not None else None)
    return majority_vote(answers)


def run_adversarial(
    client: OpenAI,
    model: str,
    problem: str,
    problem_id: int,
    rounds: int = ADV_ROUNDS,
) -> tuple[int | None, bool, str]:
    transcript_parts = []

    proposer_history = [
        {"role": "system", "content": PROPOSER_SYSTEM},
        {"role": "user", "content": f"Solve this math problem:\n\n{problem}"},
    ]
    proposal = call_model(client, model, proposer_history, temperature=0.0,
                          problem_id=problem_id, label="adv_proposal_r0")
    if proposal is None:
        return None, False, "[FAILED: initial proposal returned None]"

    initial_answer = extract_answer(proposal)
    proposer_history.append({"role": "assistant", "content": proposal})
    transcript_parts.append(f"=== INITIAL PROPOSAL ===\n{proposal}")

    current_proposal = proposal
    final_answer = initial_answer

    for round_num in range(1, rounds + 1):
        critic_messages = [
            {"role": "system", "content": CRITIC_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Problem:\n{problem}\n\n"
                    f"Proposed solution (Round {round_num}):\n{current_proposal}\n\n"
                    "Identify any errors in reasoning or arithmetic. "
                    "Be specific. If correct, say 'No errors found. The solution is correct.'"
                ),
            },
        ]
        critique = call_model(client, model, critic_messages, temperature=0.0,
                              problem_id=problem_id, label=f"adv_critique_r{round_num}")
        if critique is None:
            critique = "[Critic failed to respond — skipping this round]"

        transcript_parts.append(f"\n=== CRITIQUE (Round {round_num}) ===\n{critique}")

        no_errors = re.search(
            r"no errors found|solution is correct|the answer is correct",
            critique,
            re.IGNORECASE,
        )
        if no_errors:
            transcript_parts.append(
                f"\n[INFO] Critic found no errors in round {round_num}. Stopping early."
            )
            break

        proposer_history.append(
            {
                "role": "user",
                "content": (
                    f"A mathematical reviewer provided this feedback on your solution:\n\n"
                    f"{critique}\n\n"
                    "Carefully consider this feedback. If any errors are identified, "
                    "correct them and show your revised working. "
                    "If you believe your original solution is correct, explain why the "
                    "feedback is mistaken. "
                    "End your response with '#### <number>'."
                ),
            }
        )
        revision = call_model(client, model, proposer_history, temperature=0.0,
                              problem_id=problem_id, label=f"adv_revision_r{round_num}")
        if revision is None:
            transcript_parts.append(
                f"\n[WARN] Model A failed to produce revision in round {round_num}."
            )
            break

        proposer_history.append({"role": "assistant", "content": revision})
        transcript_parts.append(f"\n=== REVISION (Round {round_num}) ===\n{revision}")
        current_proposal = revision
        final_answer = extract_answer(revision)

    answer_changed = (
        final_answer is not None
        and initial_answer is not None
        and final_answer != initial_answer
    )
    transcript = "\n".join(transcript_parts)
    return final_answer, answer_changed, transcript


def load_completed_ids(path: Path) -> set[int]:
    if not path.exists():
        return set()
    completed = set()
    try:
        with open(path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    completed.add(int(row["problem_id"]))
                except (KeyError, ValueError):
                    pass
    except Exception as exc:
        print(f"[WARN] Could not read existing {path}: {exc}. Starting fresh.")
    return completed


def write_row(path: Path, row: dict, write_header: bool) -> None:
    try:
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
    except Exception as exc:
        print(
            f"\n[ERROR] Could not write row for problem {row.get('problem_id')} "
            f"to {path}: {exc}\n"
            f"        Raw row data: {row}\n"
        )


def main() -> None:
    print("=" * 65)
    print("  GSM8K Adversarial Cooperation Experiment")
    print("=" * 65)

    client = make_client()
    model = resolve_model_name(client)
    print(f"[INFO] Using model: {model}")
    print(f"[INFO] Running {N_PROBLEMS} problems | SC samples: {SC_SAMPLES} | ADV rounds: {ADV_ROUNDS}")

    print("\n[INFO] Loading GSM8K test set from HuggingFace ...")
    try:
        dataset = load_dataset("gsm8k", "main", split="test")
    except Exception as exc:
        _fatal(
            f"Could not load GSM8K dataset: {exc}\n"
            "       Check your internet connection. "
            "The dataset (~5MB) downloads automatically on first run."
        )

    problems = list(dataset)[:N_PROBLEMS]
    print(f"[INFO] Loaded {len(problems)} problems.")

    results_path = Path(RESULTS_FILE)
    completed_ids = load_completed_ids(results_path)
    needs_header = not results_path.exists() or results_path.stat().st_size == 0

    if completed_ids:
        print(
            f"[INFO] Found existing results for {len(completed_ids)} problems. "
            "Resuming from where we left off."
        )

    remaining = [p for i, p in enumerate(problems) if i not in completed_ids]
    print(f"[INFO] Problems remaining: {len(remaining)}")

    if not remaining:
        print("\n[INFO] All problems already completed. Nothing to do.")
        print(f"       Results are in: {results_path.resolve()}")
        return

    print(f"\n[INFO] Starting experiment. Results saved to: {results_path.resolve()}")
    print("[INFO] Safe to Ctrl+C — progress is saved after every problem.\n")

    problems_done = 0
    problems_failed = 0

    with tqdm(total=len(remaining), unit="problem", ncols=72) as pbar:
        for item in remaining:
            problem_id = next(i for i, p in enumerate(problems) if p is item)
            question = item["question"]
            ground_truth = extract_answer(item["answer"])

            if ground_truth is None:
                tqdm.write(
                    f"[WARN] Problem {problem_id}: could not extract ground truth "
                    f"from '{item['answer'][:80]}'. Skipping."
                )
                pbar.update(1)
                continue

            greedy_answer = run_greedy(client, model, question, problem_id)
            sc_answer = run_self_consistency(client, model, question, problem_id)
            adv_answer, adv_changed, adv_transcript = run_adversarial(
                client, model, question, problem_id
            )

            greedy_correct = int(greedy_answer == ground_truth) if greedy_answer is not None else 0
            sc_correct     = int(sc_answer == ground_truth)     if sc_answer is not None else 0
            adv_correct    = int(adv_answer == ground_truth)    if adv_answer is not None else 0

            if greedy_answer is None and sc_answer is None and adv_answer is None:
                problems_failed += 1

            row = {
                "problem_id":         problem_id,
                "ground_truth":       ground_truth,
                "greedy_answer":      greedy_answer if greedy_answer is not None else "FAILED",
                "greedy_correct":     greedy_correct,
                "sc_answer":          sc_answer if sc_answer is not None else "FAILED",
                "sc_correct":         sc_correct,
                "adv_answer":         adv_answer if adv_answer is not None else "FAILED",
                "adv_correct":        adv_correct,
                "adv_answer_changed": int(adv_changed),
                "adv_transcript":     adv_transcript.replace("\n", " | "),
            }
            write_row(results_path, row, write_header=needs_header)
            needs_header = False

            problems_done += 1
            if (problems_done % 10) == 0:
                done_so_far = len(completed_ids) + problems_done
                tqdm.write(
                    f"[Progress] {done_so_far}/{N_PROBLEMS} complete | "
                    f"last problem #{problem_id} — "
                    f"G:{greedy_correct} SC:{sc_correct} ADV:{adv_correct}"
                )

            pbar.update(1)

    print("\n" + "=" * 65)
    print("  Experiment complete.")
    print(f"  Results saved to: {results_path.resolve()}")
    print(f"  Problems completed this run: {problems_done}")
    if problems_failed > 0:
        print(
            f"  [WARN] {problems_failed} problem(s) had all three conditions fail. "
            "These appear as FAILED in the CSV."
        )
    print("  Next step: python analyze_results.py")
    print("=" * 65)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(
            "\n\n[INFO] Experiment interrupted by user (Ctrl+C).\n"
            "       All completed problems have been saved to results.csv.\n"
            "       Re-run python run_experiment.py to resume automatically.\n"
        )
        sys.exit(0)
