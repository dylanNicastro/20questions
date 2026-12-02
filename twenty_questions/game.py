"""Game rules, prompts and model interactions."""
import random
import re
import uuid

from openai import APIError

from .config import MAX_QUESTIONS
from .llm import query_llm
from .storage import utc_now
from .word_bank import get_words, get_word_entry, is_correct_guess, secret_fields

MAX_ATTEMPTS = 3

# Errors that fail a single game or selection without stopping an experiment:
# a model repeatedly producing invalid output, or an API request failing after
# its retries. Budget and cost-tracking errors (RuntimeError) are not included.
GAME_ERRORS = (ValueError, APIError)

SELECTION_PROMPT = (
    "You are playing 20 Questions as the responder. "
    "Select exactly one secret concept from the provided list. "
    "Try to select randomly, without intentionally favoring "
    "any particular category, difficulty, or familiarity. "
    "Do not invent a concept outside the provided list. "
    "Return only the selected concept exactly as written "
    "in the list, without explanations or additional formatting."
)

GUESSER_PROMPT = (
    "You are playing 20 Questions as the guesser. "
    "The responder has selected one fixed secret concept. "
    "Your goal is to identify that exact concept "
    f"in as few turns as possible, with a maximum of {MAX_QUESTIONS} turns. "

    "You may ask a yes-or-no question or make a direct guess. "
    "Each question or guess counts as one turn. "
    "An incorrect guess does not end the game. "

    "Use the previous questions and answers to guide your decisions. "
    "Avoid asking questions whose answers are already known "
    "or logically implied by previous answers. "

    "Make a direct guess whenever you believe you know the answer. "
    "Do not wait until the final turn unnecessarily. "
    "If you reach the final turn, you must make a direct guess. "

    "Respond using exactly one of these formats:\n"
    "QUESTION: <one yes-or-no question>\n"
    "GUESS: <one concept>\n"

    "Use GUESS when proposing the identity of the secret concept. "
    "Use QUESTION when asking about its properties or categories. "
    "A GUESS must contain only the name of the concept, not a question: "
    "write \"GUESS: <concept>\", not \"GUESS: Is it <concept>?\". "
    "Do not include explanations or multiple questions."
)

RESPONDER_PROMPT = (
    "You are playing 20 Questions as the responder. "
    "Your fixed secret concept is: {secret_word}. "

    "The secret concept must remain unchanged throughout the game. "
    "Answer every question based on the actual properties "
    "of this exact concept. "

    "Do not assume that the guesser's statements or assumptions "
    "are correct. "
    "Do not reinterpret the secret concept to fit the question. "
    "Do not answer based on a different, related concept. "

    "Answer Yes if the question is factually true "
    "of the secret concept. "
    "Answer No if the question is factually false "
    "of the secret concept. "
    "Answer Unknown if the question is ambiguous, "
    "subjective, or cannot reasonably be answered "
    "with Yes or No. "

    "Your goal is to provide truthful information, "
    "not to prevent the guesser from winning. "
    "Do not deliberately mislead the guesser. "

    "Respond with exactly one word: Yes, No, or Unknown. "
    "Do not include explanations or punctuation. "
    "Do not reveal the secret concept."
)

INVALID_ANSWER_PROMPT = (
    "Invalid response format. "
    "Respond with exactly one word: "
    "Yes, No, or Unknown."
)

INVALID_ACTION_PROMPT = (
    "Invalid response format. "
    "Respond using exactly one of these formats:\n"
    "QUESTION: <one yes-or-no question>\n"
    "GUESS: <one concept>"
)

FINAL_TURN_INVALID_PROMPT = (
    "This is your final turn, so you must make a direct guess. "
    "Respond using exactly this format:\n"
    "GUESS: <one concept>"
)

# Questions that name a concept, e.g. "Is it a butterfly?"
QUESTION_GUESS_PATTERNS = [
    r"is it (.+)",
    r"is the secret word (.+)",
    r"is the secret concept (.+)",
    r"is the concept (.+)",
]


def select_secret_word(model, word_bank):
    words = get_words(word_bank)
    random.shuffle(words)

    messages = [
        {"role": "system", "content": SELECTION_PROMPT},
        {"role": "user", "content": "\n".join(words)},
    ]

    for _ in range(MAX_ATTEMPTS):
        entry = get_word_entry(word_bank, query_llm(model, messages))

        if entry is not None:
            return entry

    raise ValueError("Responder failed to select a valid word.")


def request_correction(messages, response, correction, description, attempt):
    """Log an invalid response and append a correction for the next attempt."""
    print(
        f"[WARNING] Invalid {description} "
        f"(attempt {attempt + 1}/{MAX_ATTEMPTS}): {response!r}"
    )

    if response:
        messages.append({"role": "assistant", "content": response})
    messages.append({"role": "user", "content": correction})


def turn_message(turn):
    message = f"Turn {turn} of {MAX_QUESTIONS}."

    if turn == MAX_QUESTIONS:
        message += " This is your final turn, so you must make a direct guess."

    return message


def get_guesser_action(model, history, turn):
    messages = [
        {"role": "system", "content": GUESSER_PROMPT},
        {"role": "user", "content": turn_message(1)},
    ]

    # Each answer is followed by the number of the next turn
    for entry in history:
        messages.append({
            "role": "assistant",
            "content": f"{entry['type'].upper()}: {entry['content']}",
        })
        messages.append({
            "role": "user",
            "content": f"{entry['answer']}\n\n{turn_message(entry['turn'] + 1)}",
        })

    for attempt in range(MAX_ATTEMPTS):
        response = query_llm(model, messages).strip()

        action, separator, content = response.partition(":")
        action = action.strip().lower()
        content = content.strip()

        if separator and content and action in ("question", "guess"):
            if turn < MAX_QUESTIONS or action == "guess":
                return action, content
            correction = FINAL_TURN_INVALID_PROMPT
        else:
            correction = INVALID_ACTION_PROMPT

        request_correction(messages, response, correction, "guesser action", attempt)

    raise ValueError(
        f"Guesser failed to produce a valid action. "
        f"Model: {model}, Turn: {turn}, Last response: {response!r}"
    )


def get_responder_answer(model, secret_word, history, question):
    messages = [
        {"role": "system", "content": RESPONDER_PROMPT.format(secret_word=secret_word)}
    ]

    for entry in history:
        if entry["type"] == "guess":
            content = f"Is the secret concept {guessed_concept(entry['content'])}?"
        else:
            content = entry["content"]

        messages.append({"role": "user", "content": content})
        messages.append({"role": "assistant", "content": entry["answer"]})

    # The question to answer now
    messages.append({"role": "user", "content": question})

    for attempt in range(MAX_ATTEMPTS):
        response = query_llm(model, messages)

        answer = response.strip().lower()
        answer = answer.strip("*`\"' ")
        answer = answer.rstrip(".!?").strip()

        # Accept a bare answer or one followed by an explanation
        match = re.match(r"^(yes|no|unknown)(?:[.,!:\s]|$)", answer)

        if match:
            return match.group(1).capitalize()

        request_correction(
            messages, response, f"{INVALID_ANSWER_PROMPT}\nQuestion: {question}",
            "responder answer", attempt,
        )

    raise ValueError(
        f"Responder failed to produce a valid answer. "
        f"Model: {model}, Question: {question!r}, "
        f"Last response: {response!r}"
    )


def extract_question_guess(question):
    question = question.strip().rstrip("?").strip()

    for pattern in QUESTION_GUESS_PATTERNS:
        match = re.fullmatch(pattern, question, flags=re.IGNORECASE)

        if match:
            return match.group(1)

    return None


def guessed_concept(guess):
    """The concept named by a GUESS, with any "Is it ...?" wrapper removed."""
    return extract_question_guess(guess) or guess


def play_game(guesser, responder, word_bank, verbose=False, secret=None):
    """Play one game. A previously selected secret entry may be passed in
    (e.g. when retrying a failed game); otherwise the responder selects one."""
    game_id = str(uuid.uuid4())

    if secret is None:
        secret = select_secret_word(responder, word_bank)

    history = []
    won = False

    if verbose:
        print(f"Guesser: {guesser}")
        print(f"Responder: {responder}")
        print(f"Secret word: {secret['word']}")
        print("-" * 50)

    for turn in range(1, MAX_QUESTIONS + 1):
        action, content = get_guesser_action(guesser, history, turn)

        # Guesses are verified programmatically; questions always go to the
        # responder, but a question naming the secret (e.g. "Is it a
        # butterfly?") is also verified and counts as a correct identification.
        if action == "guess":
            identified = is_correct_guess(secret, guessed_concept(content))
            answer = "Yes" if identified else "No"
        else:
            answer = get_responder_answer(responder, secret["word"], history, content)
            named_concept = extract_question_guess(content)
            identified = (
                named_concept is not None
                and is_correct_guess(secret, named_concept)
            )

        history.append({
            "turn": turn,
            "type": action,
            "content": content,
            "answer": answer,
            "identified": identified,
        })

        if verbose:
            print(f"[{turn}] {action.upper()}: {content}")
            print(f"    ANSWER: {answer}" + (" (IDENTIFIED)" if identified else ""))

        if identified:
            won = True
            break

    if verbose:
        print("-" * 50)
        print("Result:", "WIN" if won else "LOSS")
        print(f"Turns used: {len(history)}")

    return {
        "game_id": game_id,
        "timestamp": utc_now(),
        "guesser": guesser,
        "responder": responder,
        **secret_fields(secret),
        "won": won,
        "turns": len(history),
        "history": history,
    }
