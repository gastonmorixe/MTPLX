# Rules for agents (fork: gastonmorixe/MTPLX)

## Hard rule: run Python only through uv

Never call `python`, `python3`, `pip` or `.venv/bin/python` directly, not even for a short script. The system `python3` of macOS can be an old version, and a direct call hides which environment runs. Where `CONTRIBUTING.md` or another upstream document shows `python -m ...`, use the uv form.

| Task | Command |
|---|---|
| Code in this checkout, with its environment | `uv run --no-sync python ...` or `uv run --no-sync mtplx ...` |
| Tests in a checkout with an environment | `uv run --no-sync python -m pytest <files>` (needs the `dev` extra) |
| Tests in a worktree with no `.venv` | `PYTHONPATH="$PWD" uv run --no-project --python <other checkout>/.venv/bin/python --with pytest python -m pytest <files>` |
| New development environment | `uv sync --extra dev --extra server` |
| Package | `uv build` |
| JSON in a pipe | `jq` |
| Script that does not use MTPLX | `uv run --no-project --python 3.14 python script.py` |
| Python tool, for example ruff | `uvx ruff check <files>` |

- Keep `--no-sync` in a checkout that serves a model. Its environment can hold native kernels that were built by hand, and a sync can remove their build tools. Plain `uv run` also syncs: it sets nanobind back to the version in `uv.lock`.
- With a borrowed environment, check first that `mtplx.__file__` is in your worktree.
- Give this rule to each sub-agent that can run commands.
