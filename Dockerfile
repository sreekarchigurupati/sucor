# SuCor command-line image.
#   docker run --rm -v "$PWD":/data ghcr.io/sreekarchigurupati/sucor --help
#
# One image for every machine: SuCor runs on the CPU, with its inner loops compiled here.
# The first stage has the compiler; the image itself has only Python and the packages.
FROM python:3.12-slim AS build

RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY pyproject.toml setup.py README.md LICENSE ./
COPY sucor.py sucor_eddy.py sucor_batch.py sucor_webgpu.py sucor_wgsl.py sucor_kernels.pyx ./
RUN pip wheel --no-cache-dir --wheel-dir /wheels . tqdm

FROM python:3.12-slim

COPY --from=build /wheels /wheels
RUN pip install --no-cache-dir --no-index --find-links /wheels sucor tqdm && rm -rf /wheels

# Any user (docker run --user) gets a writable home directory.
ENV HOME=/tmp
WORKDIR /data
ENTRYPOINT ["sucor"]
CMD ["--help"]
