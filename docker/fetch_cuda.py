"""Download a matching nvcc toolchain for the CUDA 12.8 PyTorch wheels."""
import hashlib
import pathlib
import sys
import urllib.request

ARTIFACTS = {
    "cuda_nvcc-linux-x86_64-12.8.93-archive.tar.xz": "9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3",
    "cuda_cccl-linux-x86_64-12.8.90-archive.tar.xz": "0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b",
    "cuda_cudart-linux-x86_64-12.8.90-archive.tar.xz": "8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68",
}
root = pathlib.Path(sys.argv[1])
root.mkdir(exist_ok=True, parents=True)
for name, checksum in ARTIFACTS.items():
    path = root / name
    if not path.exists():
        package = name.split("-")[0]
        url = f"https://developer.download.nvidia.com/compute/cuda/redist/{package}/linux-x86_64/{name}"
        tmp = path.with_suffix(".partial")
        urllib.request.urlretrieve(url, tmp)
    else:
        tmp = path
    with tmp.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch for {name}")
    tmp.replace(path)
    print("Verified", name)
