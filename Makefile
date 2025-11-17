.PHONY: dev test test-models
dev:
	python -m uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

test:
	python -m pytest tests/ -v

test-models:
	python tests/test_call_models.py
