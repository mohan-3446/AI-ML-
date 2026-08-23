
.PHONY: test scan demo docker
test:
	python -m pytest -q tests

scan:
	python -m airemedy scan .

demo:
	python -m airemedy scan ./examples/fixtures/sample.py

docker:
	docker build -t airemedy-python:local .
