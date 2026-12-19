ARG BASE=python:3.12-slim-trixie
FROM ${BASE} AS toolkit
RUN if ! command -v g++ >/dev/null || ! command -v make >/dev/null; then \
      sed -i 's|http://deb.debian.org|https://deb.debian.org|g' /etc/apt/sources.list.d/debian.sources && \
      apt-get update && apt-get install -y --no-install-recommends g++ make && apt-get clean; \
    fi

ENV CUDA_HOME=/opt/cuda PATH=/opt/cuda/bin:$PATH
COPY fetch_cuda.py /tmp/fetch_cuda.py
RUN --mount=type=bind,target=/input --mount=type=tmpfs,target=/tmp/build \
    mkdir -p /tmp/build/cuda /opt/cuda && \
    if [ -d /input/.cache/cuda ]; then cp /input/.cache/cuda/*.tar.xz /tmp/build/cuda/; fi && \
    python /tmp/fetch_cuda.py /tmp/build/cuda && \
    python -c 'import tarfile,glob; [tarfile.open(f).extractall("/tmp/build/toolkit",filter="data") for f in glob.glob("/tmp/build/cuda/*.tar.xz")]' && \
    for dir in /tmp/build/toolkit/*; do cp -a "$dir/." /opt/cuda/ || exit 1; done && \
    ln -s lib /opt/cuda/lib64 && nvcc --version
# Debian trixie (glibc 2.41) declares sinpi/cospi and their float variants noexcept.
RUN sed -E -i '/^extern .* (sin|cos)pif?\((double|float) x\);$/s/;$/ noexcept;/' /opt/cuda/include/crt/math_functions.h && \
    echo '__global__ void check_kernel() {}' > /tmp/check.cu && \
    nvcc -std=c++20 -arch=sm_86 -c /tmp/check.cu -o /tmp/check.o

FROM toolkit AS runtime
COPY requirements.lock /tmp/requirements.lock
RUN --mount=type=bind,target=/input \
    if [ -d /input/.cache/wheels ]; then export PIP_NO_INDEX=1 PIP_FIND_LINKS=/input/.cache/wheels; fi && \
    python -m pip install --no-cache-dir --disable-pip-version-check -r /tmp/requirements.lock && pip check
# FlashInfer JIT expects development headers under CUDA_HOME.
RUN set -e; nvidia=/usr/local/lib/python3.12/site-packages/nvidia; \
    for pkg in cublas cuda_nvrtc curand cusparse; do \
        for header in "$nvidia/$pkg/include/"*.h; do ln -s "$header" /opt/cuda/include/; done; \
        for lib in "$nvidia/$pkg/lib/"*.so.*; do ln -s "$lib" "/opt/cuda/lib/$(basename "${lib%%.so.*}").so"; done; \
    done
ENV PYTHONPATH=/work/mini-sglang/python PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MAX_JOBS=2 NVCC_THREADS=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
WORKDIR /work/mini_sglang_cookbook
CMD ["bash"]
