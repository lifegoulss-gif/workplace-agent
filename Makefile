.PHONY: install test eval demo serve lint
install: ; pip install -r requirements.txt
test: ; python -m pytest -q
eval: ; python -m evals.run
demo: ; python -m workplace_agent demo
serve: ; python -m workplace_agent serve
lint: ; ruff check .
