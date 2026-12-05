# MicroDet inference server (Studio API + prediction), CPU by default.
#   docker build -t microdet:dev .
#   docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu128 -t microdet:gpu .
# Only src/microdet is copied: datasets, runs and weights never enter the image (see .dockerignore).
FROM python:3.12-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MICRODET_CACHE=/tmp/microdet-cache

RUN pip install torch torchvision --index-url "${TORCH_INDEX}"

WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY src/microdet ./src/microdet
RUN pip install ".[onnx,web]" && rm -rf /build

RUN useradd --create-home --uid 10001 microdet
USER microdet
WORKDIR /models
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

# Binding beyond loopback requires MICRODET_API_TOKEN; the server refuses to start without it.
ENTRYPOINT ["microdet"]
CMD ["studio", "--host=0.0.0.0", "--port=8000"]
