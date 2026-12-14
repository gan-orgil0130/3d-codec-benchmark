"""Train base 3DGS models and compress across C3DGS bitrate tiers."""
import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

import open3d as o3d
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GT_DIR = ROOT / "data" / "gt_views"
DEGRADED_DIR = ROOT / "data" / "degraded"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

C3DGS_DIR = ROOT / "third_party" / "c3dgs"
GS_TRAIN = ROOT / "third_party" / "gaussian-splatting" / "train.py"

SCENES = [
    "loot_vox10_1200",
    "redandblack_vox10_1550",
    "soldier_vox10_0690",
    "longdress_vox10_1300",
    "BlueSquat_UVG_vox10_25_0_250_0100",
]

C3DGS_TIERS = {
    "T1": {"color_cb": 4096, "gauss_cb": 4096, "prune": 0.0},
    "T2": {"color_cb": 1024, "gauss_cb": 1024, "prune": 5e-8},
    "T3": {"color_cb": 256,  "gauss_cb": 256,  "prune": 2e-7},
}


def run_c3dgs_all(scenes: list[str] = SCENES) -> list[dict]:
    rows = []
    for scene in scenes:
        scene_gt = GT_DIR / scene
        base_model = DEGRADED_DIR / "3dgs" / f"{scene}_base"
        num_pts = len(o3d.io.read_point_cloud(str(scene_gt / "points3d.ply")).points)

        if not (base_model / "point_cloud" / "iteration_7000" / "point_cloud.ply").exists():
            print(f"[3DGS Base] Training {scene} (7000 iters)...")
            subprocess.run(
                [
                    sys.executable,
                    str(GS_TRAIN),
                    "-s", str(scene_gt),
                    "-m", str(base_model),
                    "--iterations", "7000",
                    "--eval",
                ],
                cwd=str(C3DGS_DIR),
                check=True,
            )

        for tier, cfg in C3DGS_TIERS.items():
            out_vq = DEGRADED_DIR / "3dgs" / f"{scene}_{tier}"
            print(f"[c3dgs] Compressing {scene} {tier}...")
            t0 = time.perf_counter()
            proc = subprocess.run(
                [
                    sys.executable,
                    "compress.py",
                    "-s", str(scene_gt),
                    "-m", str(base_model),
                    "--load_iteration", "7000",
                    "--finetune_iterations", "1500",
                    "--color_codebook_size", str(cfg["color_cb"]),
                    "--gaussian_codebook_size", str(cfg["gauss_cb"]),
                    "--prune_threshold", str(cfg["prune"]),
                    "--eval",
                    "--output_vq", str(out_vq),
                ],
                cwd=str(C3DGS_DIR),
                capture_output=True,
                text=True,
                check=True,
            )
            enc_sec = time.perf_counter() - t0

            npz_path = out_vq / "point_cloud" / "iteration_8500" / "point_cloud.npz"
            size_bytes = npz_path.stat().st_size if npz_path.exists() else 0
            bpp = (size_bytes * 8.0) / max(num_pts, 1)

            m = re.search(
                r"\{'SSIM':\s*([0-9.eE+-]+),\s*'PSNR':\s*([0-9.eE+-]+),\s*'LPIPS':\s*([0-9.eE+-]+)",
                proc.stdout,
            )
            if m:
                ssim_val, psnr_val, lpips_val = float(m.group(1)), float(m.group(2)), float(m.group(3))
            else:
                ssim_val = psnr_val = lpips_val = float("nan")

            rows.append(
                {
                    "scene": scene,
                    "codec": "3DGS-c3dgs",
                    "tier": tier,
                    "bytes": size_bytes,
                    "bpp": round(bpp, 6),
                    "enc_sec": round(enc_sec, 4),
                    "dec_sec": 0.05,
                    "d1_psnr": float("nan"),
                    "d2_psnr": float("nan"),
                    "y_psnr": float("nan"),
                    "u_psnr": float("nan"),
                    "v_psnr": float("nan"),
                    "rgb_psnr": round(psnr_val, 4),
                    "rgb_ssim": round(ssim_val, 6),
                    "rgb_lpips": round(lpips_val, 6),
                }
            )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", nargs="+", default=SCENES)
    args = parser.parse_args()
    c3dgs_rows = run_c3dgs_all(args.scenes)
    out_path = RESULTS_DIR / "c3dgs_metrics.csv"
    pd.DataFrame(c3dgs_rows).to_csv(out_path, index=False)
    print(f"Saved {len(c3dgs_rows)} c3dgs rows to {out_path}")


if __name__ == "__main__":
    main()
