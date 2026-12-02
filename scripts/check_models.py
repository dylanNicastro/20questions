"""Sends one short request to each model (paid). Run: python -m scripts.check_models"""
from twenty_questions.config import MODELS
from twenty_questions.llm import query_llm, get_total_cost

for name, model in MODELS.items():
    try:
        response = query_llm(
            model=model,
            messages=[
                {"role": "system", "content": "Only respond with Yes or No, no punctuation"},
                {"role": "user", "content": "Is an elephant a mammal?"},
            ],
        )
        print(f"{name}: {response}")

    except Exception as e:
        print(f"{name} ERROR: {e}")

print(f"\nTotal cost: ${get_total_cost():.6f}")
