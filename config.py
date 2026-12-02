MODELS = {
    "GPT": "openai/gpt-4o-mini",
    "DeepSeek": "deepseek/deepseek-v4-flash-0731",
    "Gemini": "google/gemini-2.5-flash-lite",
    "Llama": "meta-llama/llama-3.3-70b-instruct",
}

# Extra OpenRouter request parameters per model. Reasoning is disabled for
# DeepSeek so it runs as a general-purpose (non-reasoning) model, and
# require_parameters routes only to providers that honour that setting.
MODEL_PARAMS = {
    "deepseek/deepseek-v4-flash-0731": {
        "reasoning": {"enabled": False},
        "provider": {"require_parameters": True},
    },
}

MAX_QUESTIONS = 20
TEMPERATURE = 0.7
MAX_TOKENS = 128

WORD_BANK_PATH = "data/word_bank.json"

# Experiment A: controlled gameplay
SEED = 42
CONCEPTS_PER_CATEGORY = 5
RESULTS_PATH = "results/games.jsonl"
FAILURES_PATH = "results/failures.jsonl"
MAX_GAME_ATTEMPTS = 3

# Experiment B: word selection bias
SELECTIONS_PER_MODEL = 200
SELECTIONS_PATH = "results/word_selections.jsonl"

BUDGET_USD = 20.00
