from collections import Counter
from word_bank import (
    load_word_bank,
    get_words,
    get_word_entry,
    is_correct_guess
)

bank = load_word_bank()

print(f"Total words: {len(bank)}")
print(f"Unique words: {len(set(get_words(bank)))}")

print("\nCategory distribution:")

counts = Counter(entry["category"] for entry in bank)

for category, count in counts.items():
    print(f"{category}: {count}")

entry = get_word_entry(bank, "smartphone")

print("\nGuess verification:")
print(is_correct_guess(entry, "smartphone"))
print(is_correct_guess(entry, "cell phone"))
print(is_correct_guess(entry, "laptop"))