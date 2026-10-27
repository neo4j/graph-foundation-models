# Agent instructions

This repository trains and evaluates graph foundation models. Obey these rules in all tasks.
Do not modify anything in this file.

## Code

- Never commit, push or raise PR. Human reviews and commits all changes.
- Write self-explanatory code with no inline comment. Every class and method should have a docstring.
- Prefer concise, easy-to-understand code.
- Do not add redundant or defensive error handling. Do not handle corner cases that cannot occur.
- Follow the naming conventions and coding standards of Pytorch source code.
- Introduce abstraction (new class or method) whenever there is actual common functionality that can greatly reduce duplication and adds clarity. Otherwise, favor simple code even at the cost of some duplication.
- Avoid wrapping unnecessary data classes. Use pytorch native tensors and indexing whenever possible.
- When you run any file, consider how long it takes on the given computer. Run small tests on small datasets only. Do not OOM and kill the machine.

## Writing

- Write all English approximately 50% of the way to ASD-STE100. Use it as a direction, not a strict rule.
- Keep text succinct, accurate and easy to understand. Use short sentences and simple words.

## Environment

- Pin dependencies versions with `==` and not `<,>,<=,>=` in pyproject.toml for uv.
- Lint and format with `uv run ruff check .` and `uv run ruff format .`.