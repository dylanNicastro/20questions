"""Records the configuration an experiment ran with, next to its results.

The config is saved as <output>.run_config.json when an experiment first starts.
Resuming with a different config is refused, so a results file never mixes
settings. Each session's git commit is appended to the file's "sessions" list.
"""
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import game
import word_bank
from config import MODELS, MODEL_PARAMS, TEMPERATURE, MAX_TOKENS, MAX_QUESTIONS


def config_path(output_path):
    return Path(output_path).with_suffix(".run_config.json")


def build_run_config(**experiment_settings):
    """Everything that affects results: models, parameters, prompts, matching rules."""
    return {
        **experiment_settings,
        "models": MODELS,
        "model_params": MODEL_PARAMS,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "max_questions": MAX_QUESTIONS,
        "max_attempts_per_call": game.MAX_ATTEMPTS,
        "prompts": {
            "selection": game.SELECTION_PROMPT,
            "guesser": game.GUESSER_PROMPT,
            "responder": game.RESPONDER_PROMPT,
            "invalid_answer": game.INVALID_ANSWER_PROMPT,
            "invalid_action": game.INVALID_ACTION_PROMPT,
            "final_turn_invalid": game.FINAL_TURN_INVALID_PROMPT,
            "turn_message_example": game.turn_message(1),
            "final_turn_message": game.turn_message(MAX_QUESTIONS),
        },
        "matching": {
            "question_guess_patterns": game.QUESTION_GUESS_PATTERNS,
            "generic_qualifiers": list(word_bank.GENERIC_QUALIFIERS),
        },
        "word_bank_sha256": word_bank_hash(),
    }


def word_bank_hash():
    """Hash of the word bank's content, unaffected by line endings or formatting
    (git may convert line endings differently on another machine)."""
    content = json.dumps(word_bank.load_word_bank(), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def git_state():
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(subprocess.run(
            # Results change during runs; only code and data changes matter here
            ["git", "status", "--porcelain", "--", ".", ":(exclude)results"],
            capture_output=True, text=True, check=True,
        ).stdout.strip())
        return {"git_commit": commit, "uncommitted_changes": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "uncommitted_changes": None}


def save_or_check_run_config(output_path, config):
    """Save the config on first run; on resume, refuse if it has changed."""
    path = config_path(output_path)
    config = json.loads(json.dumps(config))  # Normalize (e.g. tuples -> lists)

    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        changed = sorted(
            key for key in config.keys() | saved["config"].keys()
            if config.get(key) != saved["config"].get(key)
        )

        if changed:
            raise ValueError(
                f"Configuration differs from {path} in: {', '.join(changed)}. "
                f"Use a different --output, or restore the original settings."
            )
    else:
        saved = {"config": config, "sessions": []}

    session = {"started": datetime.now(timezone.utc).isoformat(), **git_state()}
    saved["sessions"].append(session)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(saved, indent=4, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if session["uncommitted_changes"]:
        print("[WARNING] Uncommitted code changes; commit before real runs.")
