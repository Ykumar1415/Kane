# CPU-only image; weights are not fetched during the build.
FROM python:3.12-slim

WORKDIR /app

RUN groupadd --gid 1000 kane \
    && useradd --uid 1000 --gid kane --create-home --shell /bin/bash kane

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -e ".[serve]" \
    && chown -R kane:kane /app

USER kane

EXPOSE 8000

CMD ["kane-serve", "--host", "0.0.0.0", "--port", "8000"]
