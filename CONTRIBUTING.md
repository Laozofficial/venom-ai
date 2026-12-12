# Contributing to venom-ai

Read the Venom constitution first:
https://github.com/Laozofficial/venom/blob/main/docs/design.md

Rules that matter most here:

- The core installs nothing. Each provider's own package is an extra, imported only when that
  provider is used, with a clear error that names the `pip install` to run.
- Agents, tools and messages are provider-neutral. Anything one provider does differently
  lives in its driver under `venom_ai/providers/`, nowhere else.
- A tool never ends a run. Whatever goes wrong inside one is reported to the model as the
  tool's result.
- No test calls a real model. Tests use `Ai.fake()` or a stand-in for the provider's client,
  and `Ai.preventStrayRequests()` is on for every test.
- Nothing here imports Venom except `venom_ai/venom.py` and `venom_ai/commands.py`, so the
  package also works in a plain Python project.
- Readable variable names everywhere. No single-letter names.
- camelCase methods and `this` instead of `self`, like every Venom package.

## Running the tests

```powershell
pip install -e ".[dev]"
pytest
```

## Commits

Describe the change in plain words. One topic per commit.
