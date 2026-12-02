import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError, APIConnectionError, InternalServerError

from config import TEMPERATURE, MAX_TOKENS, BUDGET_USD, MODEL_PARAMS

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
    max_retries=0,  # Retries are handled by request_with_retry
)

USAGE_PATH = Path("results/api_usage.jsonl")
USAGE_PATH.parent.mkdir(parents=True, exist_ok=True)

MAX_ATTEMPTS = 5
RATE_LIMIT_WAIT = 60

# Running total, loaded from the usage log on first use. Not shared between
# concurrent processes.
_total_cost = None


def load_logged_cost():
    if not USAGE_PATH.exists():
        return 0.0

    with USAGE_PATH.open("r", encoding="utf-8") as f:
        return sum(json.loads(line)["cost"] for line in f if line.strip())


def get_total_cost():
    global _total_cost

    if _total_cost is None:
        _total_cost = load_logged_cost()

    return _total_cost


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
    if get_total_cost() >= BUDGET_USD:
        raise RuntimeError("Experiment budget reached.")

    response = request_with_retry(model, messages, temperature, max_tokens)

    usage = response.usage.model_dump()
    cost = usage.get("cost")

    if cost is None:
        raise RuntimeError("API did not return cost information.")

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_id": response.id,
        "model": model,
        "resolved_model": response.model,
        "input_tokens": usage["prompt_tokens"],
        "output_tokens": usage["completion_tokens"],
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
        "cost": float(cost),
    }

    with USAGE_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    global _total_cost
    _total_cost = get_total_cost() + record["cost"]

    # Empty responses become "" so callers treat them as invalid and retry
    return response.choices[0].message.content or ""
