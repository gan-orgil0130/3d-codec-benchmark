FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0" \
    FORCE_CUDA=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3.10-dev python3-pip \
    git cmake build-essential ninja-build pkg-config \
    libboost-all-dev libfmt-dev libegl1 libgl1 libgomp1 libx11-6 \
    && ln -sf /usr/bin/python3.10 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu124 && \
    pip install --no-cache-dir open3d==0.20.0 lpips scikit-image pandas scipy matplotlib plyfile tqdm && \
    TORCH_VER=$(python -c 'import torch; print(torch.__version__.split("+")[0])') && \
    pip install --no-cache-dir torch-scatter -f https://data.pyg.org/whl/torch-${TORCH_VER}+cu124.html

COPY patches/ patches/
COPY scripts/setup_third_party.py scripts/setup_third_party.py

RUN python scripts/setup_third_party.py

RUN cmake -S third_party/mpeg-pcc-tmc13 -B third_party/mpeg-pcc-tmc13/build -DCMAKE_BUILD_TYPE=Release && \
    cmake --build third_party/mpeg-pcc-tmc13/build -j"$(nproc)"

RUN bash third_party/mpeg-pcc-tmc2/build.sh

RUN cmake -S third_party/mpeg-pcc-dmetric/source -B third_party/mpeg-pcc-dmetric/build/Release -DCMAKE_BUILD_TYPE=Release && \
    cmake --build third_party/mpeg-pcc-dmetric/build/Release -j"$(nproc)" && \
    ln -sf Release/pc_error third_party/mpeg-pcc-dmetric/build/pc_error

RUN pip install --no-cache-dir --no-build-isolation \
        third_party/c3dgs/submodules/diff-gaussian-rasterization \
        third_party/gaussian-splatting/submodules/simple-knn \
        third_party/c3dgs/submodules/weighted_distance

ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics

RUN apt-get update && apt-get install -y --no-install-recommends \
    libusb-1.0-0 libvulkan1 mesa-vulkan-drivers libxcursor1 libxinerama1 libxrandr2 libxi6 libxxf86vm1 libosmesa6 \
    && rm -rf /var/lib/apt/lists/*

COPY scripts/ scripts/
COPY src/ src/
COPY README.md .

CMD ["bash"]
