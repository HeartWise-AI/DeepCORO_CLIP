FROM pytorch/pytorch:2.14.0-cuda13.0-cudnn9-runtime
# torch 2.14.0+cu130 matches the lockfile (uv.lock) and requires NVIDIA driver
# >=580 (CUDA 13.0's minimum) and a Turing-or-newer GPU (compute capability
# >=7.5); CUDA 13 dropped offline compilation for Maxwell/Pascal/Volta.
#
# To deploy on older GPUs/drivers instead: change the FROM line above to
#   pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
# and add this RUN after `uv sync` below (it re-pins over the lockfile's
# CUDA 13 build, same as this Dockerfile did before this change):
#   RUN uv pip install --python /opt/venv/bin/python \
#       --index-url https://download.pytorch.org/whl/cu124 \
#       torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1

RUN apt update && apt upgrade -y && apt install -y git wget libgl1-mesa-glx libglib2.0-0

# yq is pinned by version and SHA-256 (from the release's `checksums` asset);
# bump both together.
RUN wget https://github.com/mikefarah/yq/releases/download/v4.54.3/yq_linux_amd64 -O yq_linux_amd64 && \
    echo "129534601871538efe0ba4c5e62a34fb1d5f469bcb975c4fddeb467d82974973  yq_linux_amd64" | sha256sum -c - && \
    install -m 0755 yq_linux_amd64 /usr/bin/yq && \
    rm yq_linux_amd64

# Orion and HeartWise_StatPlots run inside the inference pipeline, so they are
# installed from reviewed commits, never from the default branch. Bump these
# full commit hashes (and rebuild) to take upstream changes.
ARG ORION_COMMIT=08cbe82695f7c0baff7adc0c3fe6b4da2b43fee3
ARG HEARTWISE_STATPLOTS_COMMIT=aba58379f29d54227bb919135eb09b2db874ceb4
RUN git clone --no-checkout https://github.com/HeartWise-AI/Orion.git /opt/Orion && \
    git -C /opt/Orion checkout --detach "${ORION_COMMIT}" && \
    test "$(git -C /opt/Orion rev-parse HEAD)" = "${ORION_COMMIT}"
RUN git clone --no-checkout https://github.com/HeartWise-AI/HeartWise_StatPlots.git /opt/HeartWise_StatPlots && \
    git -C /opt/HeartWise_StatPlots checkout --detach "${HEARTWISE_STATPLOTS_COMMIT}" && \
    test "$(git -C /opt/HeartWise_StatPlots rev-parse HEAD)" = "${HEARTWISE_STATPLOTS_COMMIT}"

COPY uv.lock .
COPY pyproject.toml .
COPY requirements-uv.txt .

COPY README.md .
COPY config/ config/
COPY dataloaders/ dataloaders/
COPY models/ models/
COPY projects/ projects/
COPY runners/ runners/
COPY scripts/ scripts/
COPY utils/ utils/

# Python packages only come from hashed pins (requirements-uv.txt, uv.lock). Add new
# ones to pyproject.toml and re-lock, not with a `pip install`/`uv pip install` step.
RUN pip install --no-cache-dir --require-hashes -r requirements-uv.txt
RUN uv venv --system-site-packages /opt/venv
# uv.lock pins torch 2.14.0+cu130 / torchvision 0.29.0+cu130, matching this
# image's CUDA 13.0 base, so no separate torch pin/reinstall is needed here
# (previously this step reinstalled an older cu124 build over whatever uv
# sync resolved; that override is gone now that the lockfile and base image
# agree on CUDA 13).
# Orion and HeartWise_StatPlots run from their checkouts on PYTHONPATH; installing
# them (or this project) would resolve dependencies and build backends unpinned.
# Their dependencies are locked in the `inference` group.
RUN UV_PROJECT_ENVIRONMENT=/opt/venv uv sync --locked --no-install-project --group inference

ENV VIRTUAL_ENV=/opt/venv
ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONPATH="/opt/Orion:/opt/HeartWise_StatPlots:$PYTHONPATH"

# Download model weights at build time (secret is mounted only during RUN, not persisted in image)
ARG DEEPCORO_MODELS
RUN test -n "${DEEPCORO_MODELS}" || \
    (echo "DEEPCORO_MODELS is required: comma-separated stenosis, mace, cathef, deeprv (e.g. stenosis,cathef)" >&2; exit 2)
RUN --mount=type=secret,id=api_key,target=/workspace/api_key.json \
    python utils/download_vasovision.py
RUN --mount=type=secret,id=api_key,target=/workspace/utils/api_key.json \
    cd utils && python download_pretrained_weights.py --models "${DEEPCORO_MODELS}"

# Code, the venv and weights stay root-owned and read-only for the runtime user;
# it only gets the directories the pipeline writes to.
ARG APP_UID=10001
RUN useradd --create-home --non-unique --uid "${APP_UID}" deepcoro && \
    chown deepcoro:deepcoro /workspace && \
    install -d -o deepcoro -g deepcoro /workspace/results /workspace/tmp /app/tmp
USER deepcoro

CMD ["/bin/bash"]
