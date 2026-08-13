FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-devel

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    libgl1 \
    libglfw3 \
    libosmesa6 \
    ninja-build \
    patchelf \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/yes-q-learning-icrl

COPY requirements.txt .
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt \
    && python -m pip install flash-attn==2.5.9.post1 --no-build-isolation

COPY . .

CMD ["bash"]
