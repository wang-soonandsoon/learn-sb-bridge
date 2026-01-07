# AGENTS.md (project rules)

## Working agreements
- Make small, reviewable changes. Prefer multiple small commits.
- After code changes: run `python -m pytest -q`.
- Do not add new dependencies without updating requirements.txt and explaining why.
- Keep functions short, add docstrings for public functions.
- When you finish a task: summarize changed files + how to run + expected output.

## Commands
- Create venv: `python -m venv .venv`
- Activate (mac/linux): `source .venv/bin/activate`
- Install: `pip install -r requirements.txt`
- Test: `python -m pytest -q`
- Run convert: `python scripts/convert.py --src 3 --tgt 8 --n 16 --steps 12`
