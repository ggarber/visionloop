# Development

## Checks

You need Python 3.10+, [uv](https://docs.astral.sh/uv/) and ffmpeg. `make check` runs what CI runs:

```bash
make lint        # ruff and black --check (rules in pyproject.toml), and every example compiles
make test        # unit tests: no models, GPU or API keys; the media tests need ffmpeg
make test-models # unit tests + local model tests (Qwen, YOLO); VISIONLOOP_TEST_MODEL overrides the checkpoint
make examples    # the examples end to end (scripts/run_examples.py)
make docs        # this site, strict
make build       # sdist and wheel into dist/, checked with twine
```

`make examples` runs every example that needs no GPU or API key, each server with its client on a free port and a generated test video, and checks what they print. The OpenAI ones run too when `OPENAI_API_KEY` is set. `python scripts/run_examples.py distributed` runs only the matching ones; `--list` lists them.

## Continuous integration

- **CI** (every PR and every commit to `main`): lint, the unit tests on Python 3.10 and 3.13, the examples, the docs build and the package build.
- **Docs**: when `docs/`, `mkdocs.yml` or `src/` change on `main`, the site is built and published to https://visionloop-docs.vercel.app.
- **Release**: a tag `vX.Y.Z` matching `version` in `pyproject.toml` runs CI, builds the package and publishes it to PyPI as `visionloop`, then creates the GitHub release. See [CONTRIBUTING.md](https://github.com/ggarber/visionloop/blob/main/CONTRIBUTING.md).

## Building these docs

The docs are Markdown in `docs/`, built with [MkDocs](https://www.mkdocs.org/) and the [Material](https://squidfunk.github.io/mkdocs-material/) theme. The [API reference](api.md) is generated from the docstrings by [mkdocstrings](https://mkdocstrings.github.io/). The tools are in the `docs` dependency group of `pyproject.toml`.

```bash
make docs          # build the HTML into site/  (uv run --only-group docs mkdocs build --strict)
make docs-serve    # live preview at http://127.0.0.1:8000  (uv run --only-group docs mkdocs serve)
```

Without make, run the `uv run --only-group docs mkdocs ...` commands directly. `--strict` turns warnings (such as a broken link) into errors; CI builds the docs that way. The output folder `site/` is not committed.
