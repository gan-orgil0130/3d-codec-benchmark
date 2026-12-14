#!/usr/bin/env python3
"""Preflight verification for the containerized 3D codec benchmark environment."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_BINARIES = [
    ROOT / "third_party/mpeg-pcc-tmc13/build/tmc3/tmc3",
    ROOT / "third_party/mpeg-pcc-tmc2/bin/PccAppEncoder",
    ROOT / "third_party/mpeg-pcc-tmc2/bin/PccAppDecoder",
    ROOT / "third_party/mpeg-pcc-tmc2/bin/PccAppNormalGenerator",
    ROOT / "third_party/mpeg-pcc-dmetric/build/Release/pc_error",
]


def check_binaries() -> None:
    for binary in REQUIRED_BINARIES:
        if not binary.is_file():
            raise FileNotFoundError(f"Missing compiled binary: {binary}")
        subprocess.run(
            [str(binary), "--help"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        print(f"[OK] Binary: {binary.relative_to(ROOT)}")


def check_cuda_and_extensions() -> None:
    import torch
    import diff_gaussian_rasterization  # noqa: F401
    import simple_knn  # noqa: F401
    import weighted_distance  # noqa: F401

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available inside the container.")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[OK] PyTorch {torch.__version__} | CUDA {torch.version.cuda} | GPU: {gpu_name}")
    print("[OK] CUDA extensions: diff_gaussian_rasterization, simple_knn, weighted_distance")


def check_headless_renderer() -> None:
    import numpy as np
    import open3d as o3d

    renderer = o3d.visualization.rendering.OffscreenRenderer(128, 128)
    renderer.scene.set_background([0.1, 0.2, 0.3, 1.0])
    img = np.asarray(renderer.render_to_image())
    if img.shape != (128, 128, 3) or img.sum() == 0:
        raise RuntimeError(f"Unexpected OffscreenRenderer output: shape={img.shape}, sum={img.sum()}")
    print(f"[OK] Open3D {o3d.__version__} OffscreenRenderer frame rendered: shape={img.shape}")


def main() -> int:
    print("=== 3D Codec Benchmark Environment Preflight ===")
    check_binaries()
    check_cuda_and_extensions()
    check_headless_renderer()
    print("=== All preflight checks passed ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
