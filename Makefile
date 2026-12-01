.PHONY: install data train monitor serve test lint

install:
	pip install -r requirements.txt ruff

data:
	python -m outbreak download
	python -m outbreak build

train:
	python -m outbreak train

monitor:
	python -m outbreak monitor

serve:
	python -m outbreak serve

test:
	python -m pytest -q

lint:
	ruff check .
