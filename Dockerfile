# arthouse as an MCP server over HTTP, for a ComfyUI that runs outside this container.
# It has no ComfyUI and no GPU library. README: "Serving over HTTP".
FROM python:3.12-slim

RUN pip install --no-cache-dir uv==0.11.19
WORKDIR /opt/arthouse
# The dependencies first: a change in the code does not install them again.
COPY pyproject.toml uv.lock ./
RUN uv sync --quiet --frozen --no-dev --no-cache --no-install-project
COPY . .
RUN uv sync --quiet --frozen --no-dev --no-cache \
    && useradd --create-home --uid 1000 arthouse \
    && install -d -o arthouse -g arthouse /data

USER arthouse
ENV PYTHONUNBUFFERED=1 \
    ARTHOUSE_TRANSPORT=http \
    ARTHOUSE_HTTP_HOST=0.0.0.0 \
    ARTHOUSE_HTTP_PORT=8765 \
    ARTHOUSE_DATA_DIR=/data
VOLUME /data
EXPOSE 8765
# Any connection means it is up: /mcp itself asks for the token.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python3", "-c", "import os, socket; socket.create_connection(('127.0.0.1', int(os.environ['ARTHOUSE_HTTP_PORT'])), 4).close()"]
CMD ["/opt/arthouse/.venv/bin/python", "-m", "arthouse.server"]
