FROM python:3.11.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir --require-hashes=false -r /app/requirements.txt

COPY pyproject.toml README.md SUBMISSION.md Makefile /app/
COPY src /app/src
COPY tests /app/tests

# Verify all invariants and unit tests during image build, then run end-to-end suite at container start
CMD ["sh", "-c", "python -m pytest -q && python -m src.main --mode all --seed 42"]
