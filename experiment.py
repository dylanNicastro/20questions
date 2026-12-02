"""Experiment A: controlled gameplay.

Every ordered model pairing plays the same seeded set of concepts
(CONCEPTS_PER_CATEGORY from each category), assigned directly to the responder.
"""
import argparse
import json
import random
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

from openai import APIError

from config import (
    MODELS, SEED, CONCEPTS_PER_CATEGORY, RESULTS_PATH, FAILURES_PATH,
    MAX_GAME_ATTEMPTS,
)
from game import play_game
from llm import get_total_cost
from run_config import build_run_config, save_or_check_run_config
from word_bank import load_word_bank


def load_results(path):
    path = Path(path)

    if not path.exists():
        return []

    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_result(result, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")


def select_concepts(word_bank, seed, per_category):
    """Seeded sample of per_category concepts from each category, in seeded random order."""
    rng = random.Random(seed)

    by_category = {}
    for entry in sorted(word_bank, key=lambda entry: entry["id"]):
        by_category.setdefault(entry["category"], []).append(entry)

    concepts = []
    for category in sorted(by_category):
        concepts.extend(rng.sample(by_category[category], per_category))

    rng.shuffle(concepts)
    return concepts


def play_with_retries(guesser, responder, bank, secret, seed, failures_path):
    """Play one game, retrying failures with the same secret and a fresh conversation.

    Each failed attempt is logged, and each attempt's cost is recorded on its own
    row (completed or failed), so costs are never double-counted. Returns the
    result, or None if every attempt failed. Budget and cost-tracking errors
    (RuntimeError) are not caught and stop the experiment.
    """
    for attempt in range(1, MAX_GAME_ATTEMPTS + 1):
        attempt_start_cost = get_total_cost()

        try:
            result = play_game(
                guesser=guesser, responder=responder, word_bank=bank, secret=secret
            )
        except (ValueError, APIError) as error:
            print(f"  [GAME ERROR] attempt {attempt}/{MAX_GAME_ATTEMPTS}: {error}")
            save_result({
                "status": "failed",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "seed": seed,
                "guesser": guesser,
                "responder": responder,
                "secret_word": secret["word"],
                "secret_word_id": secret["id"],
                "category": secret["category"],
                "attempt": attempt,
                "error_type": type(error).__name__,
                "error": str(error),
                "cost": get_total_cost() - attempt_start_cost,
            }, failures_path)
            continue

        result["status"] = "completed"
        result["seed"] = seed
        result["attempt"] = attempt
        result["cost"] = get_total_cost() - attempt_start_cost
        return result

    return None


def run_experiment(seed, results_path, failures_path=FAILURES_PATH, limit=None):
    """Run (or resume) Experiment A. limit caps the games played this session."""
    bank = load_word_bank()
    concepts = select_concepts(bank, seed, CONCEPTS_PER_CATEGORY)

    save_or_check_run_config(results_path, build_run_config(
        experiment="A: controlled gameplay",
        seed=seed,
        concepts_per_category=CONCEPTS_PER_CATEGORY,
        concepts=[{"id": c["id"], "word": c["word"], "category": c["category"]} for c in concepts],
        max_game_attempts=MAX_GAME_ATTEMPTS,
    ))

    results = load_results(results_path)

    # Don't mix concept sets from different seeds in one results file
    other_seeds = {result.get("seed") for result in results} - {seed}
    if other_seeds:
        raise ValueError(
            f"{results_path} contains results for seed(s) {sorted(map(str, other_seeds))}. "
            f"Use a different --output for seed {seed}."
        )

    # Resume by tracking which concepts each pairing has completed
    completed = {
        (result["guesser"], result["responder"], result["secret_word_id"])
        for result in results
        if result.get("status", "completed") == "completed"
    }

    pairings = list(product(MODELS.items(), repeat=2))
    total_games = len(pairings) * len(concepts)
    finished = sum(
        (guesser, responder, secret["id"]) in completed
        for secret in concepts
        for (_, guesser), (_, responder) in pairings
    )
    starting_cost = get_total_cost()

    print(f"Seed {seed}: {len(concepts)} concepts, {len(pairings)} pairings")
    played = 0

    # Concepts in the outer loop, so an interrupted run leaves all pairings
    # with a similar number of games over the same concepts
    for number, secret in enumerate(concepts, start=1):
        if limit is not None and played >= limit:
            break

        for (guesser_name, guesser), (responder_name, responder) in pairings:
            if (guesser, responder, secret["id"]) in completed:
                continue

            if limit is not None and played >= limit:
                break

            played += 1

            print(
                f"[{finished + 1}/{total_games}] "
                f"{guesser_name} vs {responder_name} | "
                f"concept {number}/{len(concepts)}: {secret['word']}"
            )

            result = play_with_retries(
                guesser, responder, bank, secret, seed, failures_path
            )

            if result is None:
                print(f"  FAILED after {MAX_GAME_ATTEMPTS} attempts (see {failures_path})")
                continue

            save_result(result, results_path)
            completed.add((guesser, responder, secret["id"]))
            finished += 1

            outcome = "WIN" if result["won"] else "LOSS"
            print(
                f"  {outcome} | "
                f"Turns: {result['turns']} | "
                f"Cost: ${result['cost']:.6f}"
            )

    missing = total_games - finished

    if limit is not None and played >= limit and missing:
        print(f"\nStopped after --limit {limit} games; {missing} remaining. Rerun to continue.")
    else:
        print("\nExperiment A complete.")

        if missing:
            print(f"{missing} game(s) failed; rerun to retry them.")

    print(f"Session cost: ${get_total_cost() - starting_cost:.6f}")
    print(f"Total API spending: ${get_total_cost():.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", default=RESULTS_PATH)
    parser.add_argument("--failures", default=FAILURES_PATH)
    parser.add_argument("--limit", type=int, help="Max games to play this session")
    args = parser.parse_args()

    run_experiment(args.seed, args.output, args.failures, args.limit)
