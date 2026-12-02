import json

from config import MODELS
from game import play_game
from word_bank import load_word_bank
from llm import get_total_cost

bank = load_word_bank()

starting_cost = get_total_cost()

result = play_game(
    guesser=MODELS["GPT"],
    responder=MODELS["DeepSeek"],
    word_bank=bank,
    verbose=True
)

ending_cost = get_total_cost()

print(f"\nGame cost: ${ending_cost - starting_cost:.6f}")

with open("results/test_game.json", "w", encoding="utf-8") as f:
    json.dump(result, f, indent=4, ensure_ascii=False)