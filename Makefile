PY=python

.PHONY: install audit preprocess analyze viz run-app test lint format pipeline

install:
	$(PY) -m pip install -r requirements.txt

audit:
	$(PY) -m src.schema_inspector

preprocess:
	$(PY) -m src.preprocessing

analyze:
	$(PY) -m src.analysis

viz:
	$(PY) -m src.visualizations

pipeline:
	$(PY) -m src.main

run-app:
	streamlit run app/streamlit_app.py

lint:
	ruff check .
	black --check .

format:
	black .
	isort .

test:
	pytest -q
