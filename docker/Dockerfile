# CrPuOCR training image — Linux, so torch.compile actually works.
#
# Why a container at all: on Windows torch.compile cannot run (no Triton wheel, no
# cl.exe), and on rental hosts `pip install torch` has wedged repeatedly. Here torch
# and a C++ toolchain are baked in, so provisioning never touches pypi.
#
# Build (from the repo root):
#   docker build -f docker/Dockerfile -t ghcr.io/mysterious-cart/crpucocr-train:cu128 .
#
# The code is NOT baked in — the entrypoint clones the repo at start, so the image
# records which commit ran and never goes stale.

FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    # Inductor/Triton write compiled kernels here; the entrypoint pre-populates it so
    # the first epoch does not pay the compile cost mid-run.
    TORCHINDUCTOR_CACHE_DIR=/opt/torch-cache \
    TRITON_CACHE_DIR=/opt/torch-cache/triton \
    TORCHINDUCTOR_FX_GRAPH_CACHE=1 \
    HF_HUB_DISABLE_XET=1

# Inductor shells out to a C++ compiler and uses ninja; git is needed to clone the repo.
# openssh-server is NOT optional: Vast reaches the instance over SSH and a slim base
# image ships no sshd, so the deployer would never connect.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git build-essential ninja-build ca-certificates curl openssh-server \
    && rm -rf /var/lib/apt/lists/*

# cu128 wheels bundle their own CUDA runtime, so no nvidia/cuda base image is needed
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 \
    && pip install numpy pillow pyyaml huggingface_hub tqdm

# The Netra decoder warm-start is 74 MB and never changes: baking it in removes a scp
# from provisioning and makes runs reproducible from the image alone.
COPY docker/assets/netra_best.pth /opt/models/netra_best.pth

# The run's own checkpoint (weights + Adam + epoch/step). Baking it in means a fresh
# 5090 continues from the exact batch instead of restarting the run; the entrypoint
# passes --resume automatically when it is present and the caller did not ask.
COPY docker/assets/last.pth /opt/checkpoints/last.pth

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh && mkdir -p /opt/torch-cache

WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["train"]
