# SuCor command-line image.
#   docker run --rm -v "$PWD":/data ghcr.io/sreekarchigurupati/sucor --help
#
# One image for every machine. On Intel/AMD the default PyTorch build includes CUDA: it uses an
# NVIDIA GPU when the container is started with one (docker run --gpus all ... --device cuda)
# and the CPU otherwise. On ARM the default build is CPU-only.
# For a smaller CPU-only image on Intel/AMD, build with
#   --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu
FROM python:3.12-slim

ARG TORCH_INDEX=https://pypi.org/simple

WORKDIR /src
COPY pyproject.toml README.md LICENSE sucor.py sucor_eddy.py sucor_batch.py ./
RUN pip install --no-cache-dir torch --index-url "${TORCH_INDEX}" \
    && pip install --no-cache-dir ".[dipy]" \
    && rm -rf /src

# Any user (docker run --user) gets a writable home directory.
ENV HOME=/tmp
WORKDIR /data
ENTRYPOINT ["sucor"]
CMD ["--help"]
