"""Offline descriptive statistics for Experiment A. Uses only the standard library."""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def load_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def average(values):
    values = list(values)
    return mean(values) if values else None


def normalize_question(text):
    return re.sub(r'\s+', ' ', text.casefold()).strip().rstrip('?.!').strip()


def game_metrics(game):
    history = game['history']
    questions = [t for t in history if t['type'] == 'question']
    guesses = [t for t in history if t['type'] == 'guess']
    counts = Counter(normalize_question(t['content']) for t in questions)
    return {
        'game_id': game['game_id'], 'guesser': game['guesser'],
        'responder': game['responder'], 'category': game['category'],
        'secret_word': game['secret_word'], 'won': game['won'],
        'turns': game['turns'], 'questions': len(questions),
        'explicit_guesses': len(guesses),
        'first_explicit_guess_turn': guesses[0]['turn'] if guesses else None,
        'repeated_questions': sum(n - 1 for n in counts.values()),
        'answers': dict(Counter(t['answer'].strip().casefold() for t in questions)),
        'cost': game.get('cost'),
    }


def summarize(rows):
    n = len(rows)
    wins = sum(r['won'] for r in rows)
    answers = Counter()
    for r in rows:
        answers.update(r['answers'])
    costs = [r['cost'] for r in rows if r['cost'] is not None]
    return {
        'semantic': semantic_summary(rows),
        'games': n, 'wins': wins, 'losses': n - wins,
        'win_rate': wins / n if n else None,
        'mean_turns': average(r['turns'] for r in rows),
        'mean_turns_to_win': average(r['turns'] for r in rows if r['won']),
        'mean_questions': average(r['questions'] for r in rows),
        'mean_explicit_guesses': average(r['explicit_guesses'] for r in rows),
        'mean_first_explicit_guess_turn': average(r['first_explicit_guess_turn'] for r in rows if r['first_explicit_guess_turn'] is not None),
        'games_with_explicit_guess': sum(r['explicit_guesses'] > 0 for r in rows),
        'repeated_questions': sum(r['repeated_questions'] for r in rows),
        'question_count': sum(r['questions'] for r in rows),
        'answer_counts': dict(answers),
        'answer_rates': {k: v / sum(answers.values()) for k, v in answers.items()},
        'total_cost_usd': sum(costs) if costs else None,
        'mean_cost_usd': average(costs), 'games_with_cost': len(costs),
    }


def group_summary(rows, *fields):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[f] for f in fields)].append(r)
    return [{**dict(zip(fields, key)), **summarize(group)} for key, group in sorted(groups.items())]


def semantic_summary(rows):
    paired = [r for r in rows if r['judge_won'] is not None]
    n = len(paired)
    return {
        'evaluated': n, 'total_games': len(rows),
        'coverage': n / len(rows) if rows else None,
        'strict_win_rate_on_evaluated': sum(r['won'] for r in paired) / n if n else None,
        'judge_win_rate': sum(r['judge_won'] for r in paired) / n if n else None,
        'loss_to_win': sum(not r['won'] and r['judge_won'] for r in paired),
        'win_to_loss': sum(r['won'] and not r['judge_won'] for r in paired),
        'mean_judge_turns_to_win': average(r['judge_turn'] for r in paired if r['judge_won']),
        'mean_strict_turns_to_win_on_evaluated': average(r['turns'] for r in paired if r['won']),
    }


def evaluate(games, judgments=()):
    if not games:
        raise ValueError('No games found')
    ids = [g['game_id'] for g in games]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate game IDs')
    for g in games:
        if g.get('status', 'completed') != 'completed' or g['turns'] != len(g['history']):
            raise ValueError(f"Invalid game: {g['game_id']}")
    index = {}
    versions = set()
    for j in judgments:
        gid = j['game_id']
        if gid in index or gid not in set(ids):
            raise ValueError(f'Duplicate or unknown judgment: {gid}')
        index[gid] = j
        versions.add((j['judge_model'], j['prompt_version']))
    if len(versions) > 1:
        raise ValueError('Mixed judge models or prompt versions')
    rows = [game_metrics(g) for g in games]
    for r in rows:
        j = index.get(r['game_id'])
        r['judge_won'] = r['judge_turn'] = None
        if j is not None:
            if j['original_won'] != r['won'] or j['original_turn'] != (r['turns'] if r['won'] else None):
                raise ValueError(f"Original result mismatch: {r['game_id']}")
            won, turn = j['judge_won'], j['judge_turn']
            if type(won) is not bool or (won and (type(turn) is not int or not 1 <= turn <= r['turns'])) or (not won and turn is not None):
                raise ValueError(f"Invalid judgment: {r['game_id']}")
            r.update(judge_won=won, judge_turn=turn)
    report = {'overall': summarize(rows)}
    for name, fields in [('guesser', ('guesser',)), ('responder', ('responder',)), ('pairing', ('guesser', 'responder')), ('category', ('category',)), ('concept', ('secret_word',))]:
        report['by_' + name] = group_summary(rows, *fields)
    return report, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('results/games.jsonl'))
    parser.add_argument('--output', type=Path, default=Path('results/statistics.json'))
    parser.add_argument('--per-game', type=Path, default=Path('results/game_metrics.jsonl'))
    parser.add_argument('--judgments', type=Path, default=None)
    args = parser.parse_args()
    report, rows = evaluate(load_jsonl(args.input), load_jsonl(args.judgments) if args.judgments else [])
    for path in (args.output, args.per_game):
        if path.resolve() == args.input.resolve() or (args.judgments and path.resolve() == args.judgments.resolve()):
            raise ValueError('Output must not overwrite raw games')
        path.parent.mkdir(parents=True, exist_ok=True)
    if args.output.resolve() == args.per_game.resolve():
        raise ValueError('Output paths must differ')
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    with args.per_game.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    s = report['overall']
    print(f"Games: {s['games']} | Wins: {s['wins']} | Win rate: {s['win_rate']:.2%}")
    print('Mean turns to win:', s['mean_turns_to_win'])
    if s['semantic']['evaluated']:
        print('Semantic comparison:', json.dumps(s['semantic'], indent=2))
    for r in report['by_guesser']:
        print(f"{r['guesser']}: {r['win_rate']:.2%} ({r['wins']}/{r['games']})")


if __name__ == '__main__':
    main()
