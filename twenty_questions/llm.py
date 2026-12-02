"""OpenRouter requests with retries, cost logging and budget enforcement."""
import os
import time

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError, APIConnectionError, InternalServerError

from .config import TEMPERATURE, MAX_TOKENS, BUDGET_USD, MODEL_PARAMS
from .storage import append_jsonl, load_jsonl, utc_now

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
    max_retries=0,  # Retries are handled by request_with_retry
)

USAGE_PATH = "results/api_usage.jsonl"

MAX_ATTEMPTS = 5
RATE_LIMIT_WAIT = 60

# Running total, loaded from the usage log on first use. Not shared between
# concurrent processes.
_total_cost = None


def load_logged_cost():
    return sum((record["cost"] for record in load_jsonl(USAGE_PATH)), 0.0)


def get_total_cost():
    global _total_cost

    if _total_cost is None:
        _total_cost = load_logged_cost()

    return _total_cost


def print_cost_summary(starting_cost):
    print(f"Session cost: ${get_total_cost() - starting_cost:.6f}")
    print(f"Total API spending: ${get_total_cost():.6f}")


def request_with_retry(model, messages, temperature, max_tokens):
    for attempt in range(MAX_ATTEMPTS):
        try:
            return client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body={"usage": {"include": True}, **MODEL_PARAMS.get(model, {})},
            )

        except (RateLimitError, APIConnectionError, InternalServerError) as error:
            if attempt == MAX_ATTEMPTS - 1:
                raise

            if isinstance(error, RateLimitError):
                label, wait = "RATE LIMIT", RATE_LIMIT_WAIT
            else:
                label, wait = "API ERROR", 2 ** (attempt + 1)

            print(f"[{label}] {model}. Retrying in {wait} seconds...")
            time.sleep(wait)


def query_llm(model, messages, temperature=TEMPERATURE, max_tokens=MAX_TOKENS):
    global _total_cost

    if get_total_cost() >= BUDGET_USD:
        raise RuntimeError("Experiment budget reached.")

    response = request_with_retry(model, messages, temperature, max_tokens)

    usage = response.usage.model_dump()
    cost = usage.get("cost")

    if cost is None:
        raise RuntimeError("API did not return cost information.")

    record = {
        "timestamp": utc_now(),
        "request_id": response.id,
        "model": model,
        "resolved_model": response.model,
        "input_tokens": usage["prompt_tokens"],
        "output_tokens": usage["completion_tokens"],
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "cost": float(cost),
    }
    append_jsonl(record, USAGE_PATH)
    _total_cost = get_total_cost() + record["cost"]

    # Empty responses become "" so callers treat them as invalid and retry
    return response.choices[0].message.content or ""
