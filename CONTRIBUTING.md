# Contributing

Bug reports, fixes, docs and new components are all welcome. For anything big, open an issue first so we can agree on the idea before you spend time on it.

## Setup

1. Fork the repo and clone your fork.
2. Make a virtual environment and activate it.
3. Install with the dev tools and run the tests:

```
pip install -e ".[dev,models]"
pytest
```

The tests make their own data, so you do not need a GPU or a dataset. Tests that need PyTorch or diffusers are skipped if they are not installed.

## Making a change

1. Create a branch from `main`, for example `feat/face-blur`.
2. Make the change and add a test for it.
3. Run the same checks as CI:

```
ruff check .
ruff format .
pytest
```

4. Commit with a one line [conventional commit](https://www.conventionalcommits.org) message, such as `feat: add face blur` or `fix: skip boxes outside the frame`.
5. Open a pull request that says what changed and why.

## Adding a component

[docs/architecture.md](docs/architecture.md) has a full example of adding an anonymizer. Sources, probes and utility scores work the same way.

## Rules

- Never commit real footage, crops of real people, dataset files or model weights.
- Never write a result by hand. Numbers in docs must come from a run, with the config that made them.
- Keep the base install small. Heavy packages like torch go in an optional extra.
- Keep comments short and only where the code is not clear without them.
- Be polite in issues and reviews.

## Security and privacy problems

Do not open a public issue for something that could expose people in real footage. Use "Report a vulnerability" in the Security tab of the repo.

## License of your work

By opening a pull request you agree that your work is shared under the project license, AGPL-3.0-or-later. You keep the copyright on what you wrote.
