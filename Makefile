.PHONY: data train eval serve test lint all

PYTHON := python

data:
	$(PYTHON) -m orderpulse.features.pipeline

train:
	$(PYTHON) -m orderpulse.models.trainer

eval:
	$(PYTHON) -m evaluation.model_eval
	$(PYTHON) -m evaluation.rag_eval
	$(PYTHON) -m evaluation.agent_eval

serve:
	uvicorn orderpulse.api.main:app --host 0.0.0.0 --port 8000 --reload

test:
	pytest -q --cov=orderpulse

lint:
	ruff check .
	ruff format --check .
	mypy --strict orderpulse/

all: data train eval test
