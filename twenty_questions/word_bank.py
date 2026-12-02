"""Word bank loading and guess matching."""
import json
import re
import unicodedata

from .config import WORD_BANK_PATH

# Generic qualifiers ignored at the start of a guess ("regular screwdriver").
# Descriptive qualifiers ("blue butterfly") are not ignored.
GENERIC_QUALIFIERS = (
    "regular", "standard", "normal", "ordinary", "typical",
    "generic", "common", "basic", "plain",
)
QUALIFIER_PATTERN = r"^(?:(?:" + "|".join(GENERIC_QUALIFIERS) + r")\s+)+"


def normalize_word(word):
    # Remove accents ("El Niño" -> "el nino")
    word = unicodedata.normalize("NFKD", word)
    word = "".join(char for char in word if not unicodedata.combining(char))
    word = unicodedata.normalize("NFKC", word)
    word = word.casefold().strip()
    word = word.replace("-", " ")  # "double-decker" == "double decker"
    word = word.strip(" \t\n\r.,!?\"'`*")  # Surrounding punctuation
    word = re.sub(r"^(a|an|the)\s+", "", word)  # Leading article
    word = re.sub(r"\s+", " ", word)
    return word.strip()


def load_word_bank():
    with open(WORD_BANK_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def get_words(word_bank):
    return [entry["word"] for entry in word_bank]


def secret_fields(entry):
    """The fields identifying a secret concept in result records."""
    return {
        "secret_word": entry["word"],
        "secret_word_id": entry["id"],
        "category": entry["category"],
    }


def is_correct_guess(entry, guess):
    guess = normalize_word(guess)
    candidates = {guess, re.sub(QUALIFIER_PATTERN, "", guess)}
    names = [entry["word"]] + entry["aliases"]
    return any(normalize_word(name) in candidates for name in names)


def get_word_entry(word_bank, word):
    for entry in word_bank:
        if is_correct_guess(entry, word):
            return entry

    return None
