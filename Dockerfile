# The proxy. The encoders are downloaded on the first start, pinned by SHA-256, into /app/models: mount a volume there.
FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY data_spec ./data_spec
RUN pip install --no-cache-dir -e ".[serve]" && useradd --create-home app && mkdir -p models store && chown app models store
USER app

EXPOSE 8090
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8090/health')"
ENTRYPOINT ["answercache", "serve", "--host", "0.0.0.0", "--db", "store/answers.db"]
