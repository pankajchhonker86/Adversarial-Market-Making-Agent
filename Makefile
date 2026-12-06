.PHONY: test run benchmark docker-build docker-run clean

PYTHON ?= python

test:
	$(PYTHON) -m unittest discover -s tests -v

run:
	$(PYTHON) -m unittest discover -s tests -v && $(PYTHON) -m src.main --mode all --seed 42

benchmark:
	$(PYTHON) -m src.main --mode all --seed 42

docker-build:
	docker build -t adversarial-mm-agent:1.0.0 .

docker-run: docker-build
	docker run --rm adversarial-mm-agent:1.0.0

clean:
	rm -rf __pycache__ src/__pycache__ tests/__pycache__ .pytest_cache reports/*.html reports/*.json
