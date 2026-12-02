"""Guess matching checks (free). Run: python -m tests.test_guess"""
from twenty_questions.game import extract_question_guess
from twenty_questions.word_bank import load_word_bank, get_word_entry, is_correct_guess

bank = load_word_bank()

submarine = get_word_entry(bank, "submarine")
butterfly = get_word_entry(bank, "butterfly")

assert is_correct_guess(submarine, "A submarine")
assert is_correct_guess(submarine, "SUBMARINE")
assert is_correct_guess(submarine, "Submarine.")

assert not is_correct_guess(submarine, "A boat")

assert is_correct_guess(butterfly, extract_question_guess("Is it a butterfly?"))
assert not is_correct_guess(butterfly, extract_question_guess("Is it an animal?"))

print("All tests passed.")
