# CLAUDE.md

visionloop: agents that watch video, as a graph of nodes. Read [README.md](README.md) for the layout and [docs/](docs/index.md) for the concepts. Standalone library: no app code here. Its main user is the claudecam video-analyzer runtime (`cerebrium/`), which depends on this repo by git URL, so an API change here needs a matching change there.

## Checks

```bash
make check       # all of the below: what CI runs (.github/workflows/ci.yml)
make lint        # ruff + black --check (rules in pyproject.toml), and every example and script compiles
make test        # unit tests: no GPU or models; the media tests need ffmpeg
make examples    # scripts/run_examples.py: every example that needs no GPU, end to end
make docs        # MkDocs, strict: HTML into site/
make build       # sdist + wheel, twine check
```

## Rules

- **Keep docs current:** when behaviour or an API changes, update README.md, the page in `docs/` and the examples in the same change.
- **Conventional Commits:** `type(scope): summary`, imperative, lower case, no period. Breaking API changes use `!` and a `BREAKING CHANGE:` footer.
- **Every change goes through a PR:** branch from `main`, `gh pr create`, wait for CI (`.github/workflows/ci.yml`), then `gh pr merge --squash --delete-branch`. Never push to `main` directly or merge red.
- Never commit secrets, videos or `site/`.
- **Docs** are published to https://visionloop-docs.vercel.app by `.github/workflows/docs.yml` when `docs/`, `mkdocs.yml` or `src/` change on `main` (needs the `VERCEL_TOKEN` secret). Don't deploy by hand unless asked.
- **Releases:** PyPI name `visionloop`, import name `visionloop`. To release: run `make check`, update docs and `CHANGELOG.md`, bump `version` in `pyproject.toml`, merge via PR, then push tag `vX.Y.Z`. `.github/workflows/release.yml` publishes to PyPI (trusted publishing) and creates a GitHub release with auto-generated release notes. Verify the workflow and GitHub release (`gh release view vX.Y.Z`). Tagging publishes to PyPI: only when asked.
- **Examples:** a new one that runs without a GPU or an API key goes in `scripts/run_examples.py` too.
- Keep `CHANGELOG.md` "Unreleased" current for user-visible changes.
