"""Checks the exact message payloads sent to the API. Uses a mock; no API calls.
Run: python -m tests.test_payloads
"""
from twenty_questions import game
from twenty_questions.word_bank import load_word_bank

bank = load_word_bank()
calls = []


def mock_llm(responses):
    """Replace query_llm with a mock that records each payload and replies in order."""
    replies = iter(responses)

    def fake_query_llm(model, messages, **kwargs):
        calls.append([dict(message) for message in messages])  # Snapshot
        return next(replies)

    calls.clear()
    game.query_llm = fake_query_llm


def assert_valid_roles(messages):
    """System first, then user/assistant alternating, ending with a user message."""
    assert messages[0]["role"] == "system", messages
    roles = [message["role"] for message in messages[1:]]
    assert roles and roles[-1] == "user", roles
    assert all(role in ("user", "assistant") for role in roles), roles
    assert all(a != b for a, b in zip(roles, roles[1:])), roles
    assert all(message["content"] for message in messages), messages


system = game.RESPONDER_PROMPT.format(secret_word="telescope")
question = "Is the secret concept a living organism?"

# Responder, empty history: the question must be sent as a user message
mock_llm(["No"])
assert game.get_responder_answer("R", "telescope", [], question) == "No"
assert calls == [[
    {"role": "system", "content": system},
    {"role": "user", "content": question},
]], calls

# Responder, with history: previous turns precede the current question
history = [
    {"turn": 1, "type": "question", "content": "Is it alive?", "answer": "No"},
    {"turn": 2, "type": "guess", "content": "microscope", "answer": "No"},
]
mock_llm(["Yes"])
assert game.get_responder_answer("R", "telescope", history, "Is it optical?") == "Yes"
assert calls == [[
    {"role": "system", "content": system},
    {"role": "user", "content": "Is it alive?"},
    {"role": "assistant", "content": "No"},
    {"role": "user", "content": "Is the secret concept microscope?"},
    {"role": "assistant", "content": "No"},
    {"role": "user", "content": "Is it optical?"},
]], calls

# Responder retry: the correction repeats the question
mock_llm(["I'm ready to play 20 Questions...", "No"])
assert game.get_responder_answer("R", "telescope", [], question) == "No"
assert calls[1][1:] == [
    {"role": "user", "content": question},
    {"role": "assistant", "content": "I'm ready to play 20 Questions..."},
    {"role": "user", "content": f"{game.INVALID_ANSWER_PROMPT}\nQuestion: {question}"},
], calls[1]

# Guesser, first turn: starts with a user message giving the turn number
mock_llm(["QUESTION: Is it alive?"])
game.get_guesser_action("G", [], 1)
assert calls == [[
    {"role": "system", "content": game.GUESSER_PROMPT},
    {"role": "user", "content": "Turn 1 of 20."},
]], calls

# Full game: every payload is well formed, and each responder payload
# ends with the question the guesser just asked
guesser_moves = ["QUESTION: Is it alive?", "QUESTION: Is it optical?",
                 "GUESS: microscope", "QUESTION: Is it a telescope?"]
mock_llm(["telescope", guesser_moves[0], "No", guesser_moves[1], "Yes",
          guesser_moves[2], guesser_moves[3], "Yes"])
result = game.play_game("G", "R", bank)
assert result["won"] and result["turns"] == 4, result

for payload in calls:
    assert_valid_roles(payload)

responder_payloads = [p for p in calls if p[0]["content"] == system]
asked = [m.split(": ", 1)[1] for m in guesser_moves if m.startswith("QUESTION")]
assert [p[-1]["content"] for p in responder_payloads] == asked

# A guess phrased as a question is scored on the concept it names, and the
# responder sees it as a plain identification question
mock_llm(["fog", "GUESS: Is it a rainbow?", "GUESS: Is it fog?"])
result = game.play_game("G", "R", bank)
assert result["won"] and result["turns"] == 2, result
assert result["history"][1]["content"] == "Is it fog?"  # Stored as written
assert game.guessed_concept("Is it a rainbow?") == "a rainbow"
assert game.guessed_concept("fog") == "fog"

history = [{"turn": 1, "type": "guess", "content": "Is it a rainbow?", "answer": "No"}]
mock_llm(["No"])
game.get_responder_answer("R", "fog", history, "Is it weather?")
assert calls[0][1]["content"] == "Is the secret concept a rainbow?", calls[0]

print("All payload tests passed.")
