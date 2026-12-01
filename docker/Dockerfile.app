# Shared image for prep / producer / oml / collector / analysis / local-processor.
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ libc6-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY common/   /app/common/
COPY prep/     /app/prep/
COPY producer/ /app/producer/
COPY processor/ /app/processor/
COPY oml/      /app/oml/
COPY collector/ /app/collector/
COPY analysis/ /app/analysis/
COPY tests/    /app/tests/

# Pin CPU governor expectations are the operator's job; see README.
CMD ["python", "-c", "print('rtbi app image')"]
