"""Prepare canonical input point clouds and reference normals for MPEG codecs."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

import open3d as o3d

ROOT = Path(__file__).resolve().parents[1]
PRISTINE_DIR = ROOT / "data" / "pristine"
GT_VIEWS_DIR = ROOT / "data" / "gt_views"
CANON_FRAMES = ROOT / "data" / "canonical_frames"
CANON_NORMALS = ROOT / "data" / "canonical_normals"
BIN_DIR = ROOT / "third_party" / "mpeg-pcc-tmc2" / "bin"

SCENES = [
    "loot_vox10_1200",
    "redandblack_vox10_1550",
    "soldier_vox10_0690",
    "longdress_vox10_1300",
    "BlueSquat_UVG_vox10_25_0_250_0100",
]


def resolve_normal_generator() -> Path | None:
    """Locate a platform-appropriate PccAppNormalGenerator binary if available."""
    candidates = (
        [BIN_DIR / "PccAppNormalGenerator.exe"]
        if os.name == "nt"
        else [BIN_DIR / "PccAppNormalGenerator"]
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    which_path = shutil.which("PccAppNormalGenerator")
    return Path(which_path) if which_path else None


def find_source_ply(scene: str) -> Path:
    matches = list(PRISTINE_DIR.rglob(f"{scene}.ply")) if PRISTINE_DIR.exists() else []
    if matches:
        return matches[0]
    gt_ply = GT_VIEWS_DIR / scene / "points3d.ply"
    if gt_ply.exists():
        return gt_ply
    raise FileNotFoundError(
        f"Could not locate pristine source PLY for {scene} in {PRISTINE_DIR} or {GT_VIEWS_DIR}"
    )


def estimate_normals_open3d(src_ply: Path, dst_ply: Path) -> None:
    """Fallback normal estimation via Open3D when PccAppNormalGenerator is unavailable."""
    pcd = o3d.io.read_point_cloud(str(src_ply))
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=16))
    pcd.orient_normals_consistent_tangent_plane(16)
    o3d.io.write_point_cloud(str(dst_ply), pcd, write_ascii=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=SCENES,
        help="Subset of scene names to prepare (defaults to all 5 benchmark scenes).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="Number of threads for PccAppNormalGenerator.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate canonical normals even if output files already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    CANON_FRAMES.mkdir(parents=True, exist_ok=True)
    CANON_NORMALS.mkdir(parents=True, exist_ok=True)
    normal_gen = resolve_normal_generator()

    for scene in args.scenes:
        src_ply = find_source_ply(scene)
        dst_ply = CANON_FRAMES / f"{scene}.ply"
        norm_ply = CANON_NORMALS / f"{scene}.ply"

        if not dst_ply.exists():
            shutil.copy2(src_ply, dst_ply)
            print(f"[Canonical Frame] Copied {src_ply} -> {dst_ply}")

        if args.force or not norm_ply.exists():
            used_mpeg = False
            if normal_gen is not None:
                try:
                    subprocess.run(
                        [
                            str(normal_gen),
                            f"--srcPlyPath={dst_ply}",
                            f"--dstPlyPath={norm_ply}",
                            "--startFrameNumber=0",
                            "--frameCount=1",
                            f"--nbThread={args.threads}",
                        ],
                        check=True,
                    )
                    used_mpeg = True
                except OSError as exc:
                    print(
                        f"[Warn] Could not execute {normal_gen} ({exc}); "
                        "falling back to Open3D normal estimation."
                    )

            if not used_mpeg:
                estimate_normals_open3d(dst_ply, norm_ply)

            backend = "PccAppNormalGenerator" if used_mpeg else "Open3D"
            print(f"[Canonical Normals] Generated {norm_ply} ({backend})")


if __name__ == "__main__":
    main()