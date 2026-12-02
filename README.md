# How Good Are LLMs at 20 Questions?

Four LLMs (via OpenRouter) play 20 Questions against each other as guesser and responder.

- **Experiment A** (`experiment.py`): all 16 ordered model pairings play the same 50 seeded concepts.
- **Experiment B** (`selection_experiment.py`): each model picks a secret concept 200 times, to measure selection bias.

## Setup on a new machine

Requires Python 3.14 (other recent 3.x versions will likely work) and git.

```bash
git clone <repo-url> 20questions
cd 20questions
python -m venv .venv
```

Activate the virtual environment:

```bash
.venv\Scripts\Activate.ps1      # Windows PowerShell
source .venv/bin/activate       # macOS / Linux
```

Then install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file in the project root (it is gitignored, so it must be recreated on each machine):

```
OPENROUTER_API_KEY=your-key-here
```

## Project layout

```
experiment.py             Experiment A entry point
selection_experiment.py   Experiment B entry point
twenty_questions/         Core code
    config.py             Models, parameters, paths, budget
    game.py               Rules, prompts, model interactions
    llm.py                OpenRouter requests, retries, cost tracking
    word_bank.py          Word bank loading and guess matching
    run_config.py         Saves each experiment's configuration
    storage.py            JSON Lines files and timestamps
scripts/                  Manual checks (some make paid API calls)
tests/                    Free, mocked tests
data/                     Word bank (plus pre-alias copy and alias proposals)
results/                  Experiment output, API usage log, pilot data
```

Run everything from the project root: paths to `data/`, `results/` and `.env` are relative to it.

## Check that everything works

In this order:

```bash
python -m tests.test_guess             # Free: guess matching
python -m tests.test_payloads          # Free: API message structure (one warning is expected)
python -m scripts.word_bank_summary    # Free: word bank statistics
python -m scripts.check_models         # Paid: one short call per model
python -m scripts.run_sample_game      # Paid: one full game, saved to results/test_game.json
```

## Running the experiments

```bash
python experiment.py --limit 16 --output results/smoke_games.jsonl --failures results/smoke_failures.jsonl
python selection_experiment.py --selections 2 --output results/smoke_selections.jsonl
```

Delete the `smoke_*` files afterwards. For the real runs, omit `--limit`, `--output` and `--failures`:

```bash
python experiment.py              # results/games.jsonl, results/failures.jsonl
python selection_experiment.py    # results/word_selections.jsonl
```

Both experiments are resumable: rerun the same command to continue after an interruption or failure.
Each output file gets a `<name>.run_config.json` recording the models, parameters, prompts, seed,
concepts, word bank hash and git commit. Resuming with different settings is refused.

## Working across machines

- Settings live in `twenty_questions/config.py`. The budget (`BUDGET_USD`) is enforced against `results/api_usage.jsonl`.
- Commit and push before switching machines, and pull before starting. Results and the API usage
  log are tracked in git, so the budget and resumption only carry over if they are up to date.
- Never run experiments on two machines at once: the results and usage logs would diverge.
- Commit code changes before real runs, so the git commit in `run_config.json` identifies the exact code.
