# Contributing

You need Python 3.10+, [uv](https://docs.astral.sh/uv/) and ffmpeg (`brew install uv ffmpeg`, or your package manager).

```bash
git clone https://github.com/ggarber/visionloop && cd visionloop
uv sync              # .venv with the package (editable) and its dependencies
make check           # lint, tests, examples, docs, package: what CI runs
```

| command | what |
|---|---|
| `make lint` / `make fix` | ruff and black formatting checks (rules in `pyproject.toml`), and every example compiles |
| `make test` | unit tests: no GPU, models or API keys |
| `make examples` | the examples end to end (`scripts/run_examples.py`); the OpenAI ones only with `OPENAI_API_KEY` |
| `make docs` / `make docs-serve` | the docs site (MkDocs, strict) |
| `make build` | sdist and wheel into `dist/`, checked with twine |

## Pull requests

- Branch from `main`, open a PR, and wait for CI to pass.
- Use [Conventional Commits](https://www.conventionalcommits.org/): `feat(detection): ...`, `fix: ...`, `docs: ...`. Breaking changes use `!` and a `BREAKING CHANGE:` footer.
- Update the README, the page in `docs/`, the examples and `CHANGELOG.md` with the change.
- A new example that runs without a GPU or an API key goes in `scripts/run_examples.py` too, so CI runs it.

## Releasing

1. Move the "Unreleased" entries in `CHANGELOG.md` under the new version, and set `version` in `pyproject.toml`.
2. Merge that, then tag the commit on `main` and push the tag: `git tag v0.2.0 && git push origin v0.2.0`.
3. The [Release workflow](.github/workflows/release.yml) checks that the tag matches the version, runs CI, builds and checks the package, publishes it to PyPI and creates the GitHub release.

Publishing uses PyPI's [trusted publishing](https://docs.pypi.org/trusted-publishers/): no token is stored. It needs, once, a publisher on PyPI for project `visionloop` (owner `ggarber`, repository `visionloop`, workflow `release.yml`, environment `pypi`) and a `pypi` environment in the repository's settings.

## Docs

The [Docs workflow](.github/workflows/docs.yml) publishes https://visionloop-docs.vercel.app when `docs/`, `mkdocs.yml` or `src/` change on `main`. It needs a `VERCEL_TOKEN` repository secret; without it the docs are built but not published.
