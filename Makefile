# visionloop tasks. Tools come from the dependency groups in pyproject.toml (dev, docs).
.PHONY: check lint fix test test-models examples docs docs-serve build clean

check: lint test examples docs build   ## everything CI runs

lint:            ## ruff, black --check, plus every example and script compiles
	uv run --only-group dev ruff check .
	uv run --only-group dev black --check .
	uv run python -m py_compile examples/*/*.py scripts/*.py

fix:             ## apply ruff's safe fixes and format with black
	uv run --only-group dev ruff check --fix .
	uv run --only-group dev black .

test:            ## unit tests: no GPU, models or API keys; the media tests need ffmpeg
	uv run python -m unittest discover tests

test-models:     ## unit tests including local models (Qwen, YOLO); set VISIONLOOP_TEST_MODEL to override
	VISIONLOOP_TEST_MODELS=1 uv run python -m unittest discover tests

examples:        ## run the examples end to end (the OpenAI ones only with OPENAI_API_KEY)
	uv run python scripts/run_examples.py

docs:            ## HTML into site/
	uv run --only-group docs mkdocs build --strict

docs-serve:      ## live preview at http://127.0.0.1:8000
	uv run --only-group docs mkdocs serve

build:           ## sdist and wheel into dist/, checked
	rm -rf dist
	uv build
	uv run --only-group dev twine check --strict dist/*

clean:
	rm -rf dist site
