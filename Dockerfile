# syntax=docker/dockerfile:1
FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir build && python -m build --wheel --outdir /wheels

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    JARVIS_HOST=0.0.0.0 JARVIS_PORT=8765 JARVIS_DATA_DIR=/data \
    JARVIS_WORKSPACE_DIR=/data/workspace JARVIS_PLUGINS_DIR=/app/plugins
RUN useradd --create-home --uid 1000 jarvis && mkdir -p /data /app/plugins && chown -R jarvis /data
COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl pytest && rm -rf /wheels
COPY plugins /app/plugins
USER jarvis
WORKDIR /app
VOLUME ["/data"]
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8765/healthz').status == 200 else 1)"
CMD ["jarvis", "serve"]
