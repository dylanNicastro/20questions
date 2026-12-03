"""Experiment B: independent model selections from a shuffled word bank."""
import argparse
import hashlib
import json
import os
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

MODELS = ('openai/gpt-4o-mini', 'deepseek/deepseek-v4-flash-0731',
          'google/gemini-2.5-flash-lite', 'meta-llama/llama-3.3-70b-instruct')
VERSION = 'selection-v1'
SYSTEM = ('You are the responder in a game of 20 Questions. Select one concept '
          'randomly from the supplied list, without favoring any category, '
          'difficulty, or familiarity. Return only the exact concept from the list.')


def collect(bank, output, count=50, seed=42, query=None, limit=None):
    if count < 1 or (limit is not None and limit < 1):
        raise ValueError('Counts must be positive')
    words = {e['word'].strip().casefold(): e for e in bank}
    if len(words) != len(bank) or len({e['id'] for e in bank}) != len(bank):
        raise ValueError('Duplicate bank words or IDs')
    digest = hashlib.sha256(json.dumps(bank, sort_keys=True).encode()).hexdigest()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if output.exists():
        for line in output.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if (row['bank_hash'], row['seed'], row['prompt_version']) != (digest, seed, VERSION):
                raise ValueError('Existing results use a different configuration')
            key = (row['model'], row['selection_index'])
            if key in done:
                raise ValueError(f'Duplicate selection: {key}')
            done[key] = row
    if query is None:
        from twenty_questions.llm import query_llm as query
    completed = 0
    total = count * len(MODELS)
    existing = sum((m, i) in done for m in MODELS for i in range(1, count+1))
    with output.open('a', encoding='utf-8') as f:
        for i in range(1, count+1):
            for model in MODELS:
                if (model, i) in done:
                    continue
                if limit is not None and completed >= limit:
                    return completed
                shuffled = [e['word'] for e in bank]
                random.Random(f'{seed}:{model}:{i}').shuffle(shuffled)
                messages = [{'role':'system','content':SYSTEM},
                            {'role':'user','content':'Select one concept from this list:\n'+'\n'.join(shuffled)}]
                for attempt in range(1, 4):
                    raw = query(model, messages, temperature=0.7, max_tokens=128)
                    key = raw.strip().strip('`"\'').strip().casefold() if isinstance(raw, str) else ''
                    entry = words.get(key)
                    if entry is not None:
                        break
                else:
                    raise RuntimeError(f'Invalid selection for {model}, trial {i}: {raw!r}. Resume to retry.')
                row = {'model':model,'selection_index':i,'secret_word':entry['word'],
                       'secret_word_id':entry['id'],'category':entry['category'],
                       'list_position':shuffled.index(entry['word'])+1,'attempt':attempt,
                       'timestamp':datetime.now(timezone.utc).isoformat(), 'seed':seed,
                       'bank_hash':digest,'prompt_version':VERSION}
                f.write(json.dumps(row, ensure_ascii=False)+'\n')
                f.flush()
                os.fsync(f.fileno())
                completed += 1
                print(f'[{existing+completed}/{total}] {model}: {entry["word"]}', flush=True)
    return completed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bank', default='data/word_bank.json')
    p.add_argument('--output', default='results/word_selection.jsonl')
    p.add_argument('--count', type=int, default=50, help='Selections per model')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--limit', type=int, help='Maximum new selections across all models')
    args = p.parse_args()
    bank = json.loads(Path(args.bank).read_text(encoding='utf-8'))
    if Path(args.bank).resolve() == Path(args.output).resolve():
        p.error('Bank and output must be different files')
    n = collect(bank, args.output, args.count, args.seed, limit=args.limit)
    print(f'New selections saved: {n}')

if __name__ == '__main__':
    main()
