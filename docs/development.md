# Development

```bash
uv sync --extra dev --extra server
uv run --no-sync python -m pytest tests/test_no_mlx_imports.py tests/test_public_cli.py tests/test_runtime_kpis.py
uv build
scripts/fresh_venv_smoke.sh
```

`uv sync` installs the versions in `uv.lock`. `--no-sync` runs in that environment without a change to it. After a change in `native/`, rebuild the engine, because a plain sync does not look at that folder:

```bash
uv sync --inexact --extra dev --extra server --reinstall-package mtplx
```

In a checkout that serves a model with the QSA kernels, always use `uv run --no-sync`. A sync or a plain `uv run` sets nanobind back to the version in `uv.lock`, and the kernel build needs another one. See [the kernel README](../native_extensions/qsa_kernels/README.md).

Keep generated artifacts, model weights, and local credentials out of Git. The release repository is a product export, not a research workspace dump.

## Release

Release artifacts are published from a clean tag:

```bash
git tag -a vX.Y.Z -m "MTPLX vX.Y.Z"
git push origin vX.Y.Z
gh release create vX.Y.Z dist/* scripts/install_macos.sh --title "MTPLX vX.Y.Z"
```

Use GitHub CLI authentication for artifact smoke tests:

```bash
gh release download vX.Y.Z --repo youssofal/mtplx --pattern 'mtplx-X.Y.Z-py3-none-any.whl'
uv tool install ./mtplx-X.Y.Z-py3-none-any.whl
mtplx help
```

PyPI publishing is wired through Trusted Publishing, not local long-lived tokens. Before enabling the upload job, configure a pending publisher on PyPI:

```text
project: mtplx
owner: youssofal
repository: MTPLX
workflow: release.yml
environment: pypi
```

The `release.yml` workflow always builds and checks artifacts for tags. PyPI
publishing is manual only:

- tag pushes build and check artifacts but do not publish
- a maintainer must run the workflow with `publish_to_pypi=true` after the tag
  exists and the local build/twine gates pass
