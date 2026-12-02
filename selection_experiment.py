"""Experiment B: word selection bias.

Asks each model to pick a secret concept from the (freshly shuffled) word bank
SELECTIONS_PER_MODEL times, without playing games.
"""
import argparse
from datetime import datetime, timezone

from openai import APIError

from config import MODELS, SELECTIONS_PER_MODEL, SELECTIONS_PATH
from experiment import load_results, save_result
from game import select_secret_word
from llm import get_total_cost
from run_config import build_run_config, save_or_check_run_config
from word_bank import load_word_bank


def run_selection_experiment(selections_per_model, output_path):
    bank = load_word_bank()

    # The target count is not part of the config, so it can be raised on resume
    save_or_check_run_config(output_path, build_run_config(
        experiment="B: word selection bias",
    ))

    # Resume from the number of successful selections per model.
    # Failed selections are logged in the same file but not counted.
    completed = {model: 0 for model in MODELS.values()}
    for record in load_results(output_path):
        if record["status"] == "selected" and record["model"] in completed:
            completed[record["model"]] += 1

    starting_cost = get_total_cost()

    # Models take turns, so an interrupted run leaves them with similar counts
    for i in range(selections_per_model):
        for name, model in MODELS.items():
            if completed[model] > i:
                continue

            record = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model": model,
            }
            start_cost = get_total_cost()

            try:
                entry = select_secret_word(model, bank)  # Shuffles the list each call
            except (ValueError, APIError) as error:
                record.update({
                    "status": "failed",
                    "error_type": type(error).__name__,
                    "error": str(error),
                })
                print(f"[{i + 1}/{selections_per_model}] {name}: FAILED ({error})")
            else:
                record.update({
                    "status": "selected",
                    "secret_word": entry["word"],
                    "secret_word_id": entry["id"],
                    "category": entry["category"],
                })
                completed[model] += 1
                print(f"[{i + 1}/{selections_per_model}] {name}: {entry['word']}")

            record["cost"] = get_total_cost() - start_cost
            save_result(record, output_path)

    missing = sum(max(0, selections_per_model - n) for n in completed.values())
    print("\nExperiment B complete.")

    if missing:
        print(f"{missing} selection(s) failed; rerun to retry them.")

    print(f"Session cost: ${get_total_cost() - starting_cost:.6f}")
    print(f"Total API spending: ${get_total_cost():.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selections", type=int, default=SELECTIONS_PER_MODEL)
    parser.add_argument("--output", default=SELECTIONS_PATH)
    args = parser.parse_args()

    run_selection_experiment(args.selections, args.output)
