# AGENTS.md

See [CLAUDE.md](CLAUDE.md) for the full repository rules and workflow.

## Commits

- Make separate, focused commits for individual changes so the commit history stays readable.
- Before committing, run lint (`ruff`), formatting (`black --check` / `make lint`), and unit tests (`make test`).

## Release Checklist

1. Run `make check` (`lint`, `test`, `examples`, `docs`, `build`).
2. Update `README.md`, `docs/`, `examples/`, and `CHANGELOG.md`.
3. Bump `project.version` in `pyproject.toml` (and `uv lock`).
4. Open a PR, wait for CI (`.github/workflows/ci.yml`), and squash-merge to `main`.
5. Tag `vX.Y.Z` on `main` and push the tag (`git push origin vX.Y.Z`).
6. Verify `.github/workflows/release.yml` succeeds — it publishes to PyPI and creates the GitHub release with release notes (`gh release view vX.Y.Z`).
