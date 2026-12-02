"""Experiment B: word selection bias.

Asks each model to pick a secret concept from the (freshly shuffled) word bank
SELECTIONS_PER_MODEL times, without playing games.
"""
import argparse

from twenty_questions.config import MODELS, SELECTIONS_PER_MODEL, SELECTIONS_PATH
from twenty_questions.game import GAME_ERRORS, select_secret_word
from twenty_questions.llm import get_total_cost, print_cost_summary
from twenty_questions.run_config import build_run_config, save_or_check_run_config
from twenty_questions.storage import append_jsonl, load_jsonl, utc_now
from twenty_questions.word_bank import load_word_bank, secret_fields


def run_selection_experiment(selections_per_model, output_path):
    bank = load_word_bank()

    # The target count is not part of the config, so it can be raised on resume
    save_or_check_run_config(output_path, build_run_config(
        experiment="B: word selection bias",
    ))

    # Resume from the number of successful selections per model.
    # Failed selections are logged in the same file but not counted.
    completed = {model: 0 for model in MODELS.values()}
    for record in load_jsonl(output_path):
        if record["status"] == "selected" and record["model"] in completed:
            completed[record["model"]] += 1

    starting_cost = get_total_cost()

    # Models take turns, so an interrupted run leaves them with similar counts
    for i in range(selections_per_model):
        for name, model in MODELS.items():
            if completed[model] > i:
                continue

            record = {"timestamp": utc_now(), "model": model}
            start_cost = get_total_cost()

            try:
                entry = select_secret_word(model, bank)  # Shuffles the list each call
            except GAME_ERRORS as error:
                record.update({
                    "status": "failed",
                    "error_type": type(error).__name__,
                    "error": str(error),
                })
                print(f"[{i + 1}/{selections_per_model}] {name}: FAILED ({error})")
            else:
                record.update({"status": "selected", **secret_fields(entry)})
                completed[model] += 1
                print(f"[{i + 1}/{selections_per_model}] {name}: {entry['word']}")

            record["cost"] = get_total_cost() - start_cost
            append_jsonl(record, output_path)

    missing = sum(max(0, selections_per_model - n) for n in completed.values())
    print("\nExperiment B complete.")

    if missing:
        print(f"{missing} selection(s) failed; rerun to retry them.")

    print_cost_summary(starting_cost)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selections", type=int, default=SELECTIONS_PER_MODEL)
    parser.add_argument("--output", default=SELECTIONS_PATH)
    args = parser.parse_args()

    run_selection_experiment(args.selections, args.output)
