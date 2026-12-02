"""Plays one full game (paid) and saves it to results/test_game.json.
Run: python -m scripts.run_sample_game
"""
import json

from twenty_questions.config import MODELS
from twenty_questions.game import play_game
from twenty_questions.llm import get_total_cost
from twenty_questions.word_bank import load_word_bank

starting_cost = get_total_cost()

result = play_game(
    guesser=MODELS["GPT"],
    responder=MODELS["DeepSeek"],
    word_bank=load_word_bank(),
    verbose=True,
)

print(f"\nGame cost: ${get_total_cost() - starting_cost:.6f}")

with open("results/test_game.json", "w", encoding="utf-8") as f:
    json.dump(result, f, indent=4, ensure_ascii=False)
