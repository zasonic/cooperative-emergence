"""
setup_check.py
==============
Pre-flight check for the GSM8K adversarial cooperation experiment.

Run this BEFORE run_experiment.py to confirm:
  1. LM Studio local server is reachable
  2. A model is loaded and responding
  3. The answer extractor correctly parses GSM8K format
  4. A minimal adversarial exchange (1 round) works end-to-end

Usage:
    python setup_check.py
"""

import sys
import re
from openai import OpenAI, APIConnectionError, APITimeoutError

# ── Configuration ─────────────────────────────────────────────────────────────
LM_STUDIO_URL   = "http://localhost:1234/v1"
LM_STUDIO_KEY   = "lm-studio"
REQUEST_TIMEOUT = 60
# ─────────────────────────────────────────────────────────────────────────────


def make_client() -> OpenAI:
    return OpenAI(
        base_url=LM_STUDIO_URL,
        api_key=LM_STUDIO_KEY,
        timeout=REQUEST_TIMEOUT,
    )


def check_server(client: OpenAI) -> str:
    try:
        models = client.models.list()
    except APIConnectionError:
        print(
            "\n[FAIL] Cannot reach LM Studio at http://localhost:1234\n"
            "       Things to check:\n"
            "         • Open LM Studio and go to the Local Server tab (<->)\n"
            "         • Load an instruction-tuned model\n"
            "         • Click 'Start Server' and wait for 'Server running on port 1234'\n"
            "         • Make sure no firewall is blocking port 1234\n"
        )
        sys.exit(1)
    except APITimeoutError:
        print(
            "\n[FAIL] LM Studio server timed out.\n"
            "       The server is running but not responding. Try restarting it.\n"
        )
        sys.exit(1)
    except Exception as exc:
        print(f"\n[FAIL] Unexpected error connecting to LM Studio: {exc}\n")
        sys.exit(1)

    model_list = list(models)
    if not model_list:
        print(
            "\n[FAIL] LM Studio server is running but no model is loaded.\n"
            "       In LM Studio → Local Server tab → select a model → Start Server.\n"
        )
        sys.exit(1)

    model_name = model_list[0].id
    print(f"[OK] LM Studio server reachable at {LM_STUDIO_URL}")
    print(f"[OK] Model loaded: {model_name}")
    return model_name


def test_inference(client: OpenAI, model_name: str) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful math tutor. "
                "Always end your answer with '#### <number>' where <number> is the final answer."
            ),
        },
        {
            "role": "user",
            "content": "What is 6 times 7? Show your work briefly.",
        },
    ]

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=0.0,
            max_tokens=256,
        )
    except APIConnectionError:
        print(
            "\n[FAIL] Lost connection to LM Studio during inference.\n"
            "       Make sure the server is still running and the model is fully loaded.\n"
        )
        sys.exit(1)
    except APITimeoutError:
        print(
            f"\n[FAIL] Inference request timed out after {REQUEST_TIMEOUT} seconds.\n"
            "       The model may still be loading. Wait 30 seconds and try again.\n"
        )
        sys.exit(1)
    except Exception as exc:
        print(f"\n[FAIL] Inference failed with unexpected error: {exc}\n")
        sys.exit(1)

    content = response.choices[0].message.content
    if not content or not content.strip():
        print(
            "\n[FAIL] The model returned an empty response.\n"
            "       Try reloading the model in LM Studio.\n"
        )
        sys.exit(1)

    print("[OK] Test inference succeeded")
    print(f"     Model response preview: {content[:120].strip()} ...")
    return content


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


def check_answer_extractor() -> None:
    cases = [
        ("Janet sells 16 eggs. #### 42", 42),
        ("The total is 1,234 dollars. #### 1234", 1234),
        ("So the answer is 7.", 7),
        ("After calculating: 3.5 + 3.5 = 7.0", 7),
        ("Negative case: she lost #### -5 dollars", -5),
    ]

    all_passed = True
    for text, expected in cases:
        result = extract_answer(text)
        if result == expected:
            print(f"[OK] Answer extractor: got {result} ✓  (input: '{text[:50]}')")
        else:
            print(
                f"[FAIL] Answer extractor: expected {expected}, got {result} "
                f"(input: '{text[:50]}')"
            )
            all_passed = False

    if not all_passed:
        print("\n[FAIL] Answer extractor has bugs. Do not proceed until this is fixed.\n")
        sys.exit(1)


def test_adversarial_round(client: OpenAI, model_name: str) -> None:
    problem = "If a store sells 3 apples for $1.50, how much does 1 apple cost?"

    proposer_system = (
        "You are a careful math problem solver. "
        "Show your reasoning step by step. "
        "End your final answer with '#### <number>'."
    )
    critic_system = (
        "You are a critical reviewer checking math solutions for errors. "
        "Point out any mistakes in reasoning or arithmetic. "
        "Be specific. If the solution is correct, say 'No errors found.'"
    )

    proposer_history = [
        {"role": "system", "content": proposer_system},
        {"role": "user", "content": f"Solve this problem:\n{problem}"},
    ]

    try:
        proposal_resp = client.chat.completions.create(
            model=model_name,
            messages=proposer_history,
            temperature=0.0,
            max_tokens=512,
        )
        proposal = proposal_resp.choices[0].message.content

        critic_history = [
            {"role": "system", "content": critic_system},
            {
                "role": "user",
                "content": (
                    f"Problem: {problem}\n\n"
                    f"Proposed solution:\n{proposal}\n\n"
                    "What errors, if any, do you see?"
                ),
            },
        ]
        critique_resp = client.chat.completions.create(
            model=model_name,
            messages=critic_history,
            temperature=0.0,
            max_tokens=512,
        )
        critique = critique_resp.choices[0].message.content

        proposer_history.append({"role": "assistant", "content": proposal})
        proposer_history.append(
            {
                "role": "user",
                "content": (
                    f"A reviewer gave this feedback on your solution:\n{critique}\n\n"
                    "Revise your answer if needed, or confirm it if you believe it is correct. "
                    "End with '#### <number>'."
                ),
            }
        )
        revised_resp = client.chat.completions.create(
            model=model_name,
            messages=proposer_history,
            temperature=0.0,
            max_tokens=512,
        )
        revised = revised_resp.choices[0].message.content
        final_answer = extract_answer(revised)

    except APIConnectionError:
        print("\n[FAIL] Lost connection during adversarial round test.\n")
        sys.exit(1)
    except APITimeoutError:
        print("\n[FAIL] Adversarial round timed out. Model may be overloaded.\n")
        sys.exit(1)
    except Exception as exc:
        print(f"\n[FAIL] Adversarial round failed: {exc}\n")
        sys.exit(1)

    if final_answer is not None:
        print(f"[OK] Minimal adversarial round completed. Final extracted answer: {final_answer}")
    else:
        print(
            "[WARN] Adversarial round completed but answer extractor returned None.\n"
            "       The model may not be following the '#### number' format reliably.\n"
            f"       Raw revised response: {revised[:200]}"
        )


def main() -> None:
    print("=" * 60)
    print("  GSM8K Experiment — Pre-flight Setup Check")
    print("=" * 60)
    print()

    client = make_client()
    model_name = check_server(client)
    test_inference(client, model_name)
    check_answer_extractor()

    print("\nRunning minimal adversarial exchange (this takes ~15 seconds) ...")
    test_adversarial_round(client, model_name)

    print()
    print("=" * 60)
    print("  ✓ All checks passed.")
    print("  You are ready to run:  python run_experiment.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
