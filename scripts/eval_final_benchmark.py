import gc
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import pandas as pd
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.prep.render_multiview import (
    DEFAULT_POINT_SIZE,
    apply_normalization,
    c2w_opengl_to_opencv_w2c,
    create_renderer,
)

GT_DIR = ROOT / "data" / "gt_views"
RESULTS_DIR = ROOT / "results"
CACHE_PATH = RESULTS_DIR / "mpeg_2d_cache.csv"


def resolve_gt_paths(scene_dir: Path) -> tuple[dict, dict, list[Path]]:
    norm_params = json.loads((scene_dir / "norm_params.json").read_text(encoding="utf-8"))
    tf_test = json.loads((scene_dir / "transforms_test.json").read_text(encoding="utf-8"))

    gt_files = []
    for idx, frame in enumerate(tf_test["frames"]):
        rel = frame.get("file_path", f"test/r_{idx:03d}")
        p = scene_dir / rel
        if p.suffix == "":
            p = p.with_suffix(".png")
        if not p.exists():
            p = scene_dir / "test" / f"r_{idx:03d}.png"
        gt_files.append(p)
    return norm_params, tf_test, gt_files


def _render_worker(task: tuple[str, dict, dict, int]) -> list[np.ndarray]:
    """Isolated single-process Open3D Vulkan render worker (1 OS process per PLY)."""
    ply_path_str, norm_params, tf_test, res = task
    raw_pcd = o3d.io.read_point_cloud(ply_path_str)
    norm_pcd, _ = apply_normalization(
        raw_pcd,
        bbox_center=norm_params["bbox_center"],
        scale=float(norm_params["scale"]),
    )

    bg_rgb = norm_params.get("background_rgb", [0, 0, 0])
    is_black = bg_rgb[0] == 0

    material = o3d.visualization.rendering.MaterialRecord()
    material.shader = "defaultUnlit"
    material.point_size = float(norm_params.get("point_size", DEFAULT_POINT_SIZE))

    cam_angle_x = float(tf_test["camera_angle_x"])
    focal = 0.5 * res / math.tan(0.5 * cam_angle_x)
    intrinsic = o3d.camera.PinholeCameraIntrinsic(res, res, focal, focal, res / 2.0, res / 2.0)

    w2c_list = [
        c2w_opengl_to_opencv_w2c(np.asarray(frame["transform_matrix"], dtype=np.float64))
        for frame in tf_test["frames"]
    ]

    renderer = create_renderer(resolution=res, white_background=not is_black)
    geom_name = "normalized_cloud"
    renderer.scene.add_geometry(geom_name, norm_pcd, material)

    # Warmup Filament VBO upload before capturing pose 0
    warmup_order = [1, 0] if len(w2c_list) > 1 else [0, 0]
    for w_idx in warmup_order:
        renderer.setup_camera(intrinsic, w2c_list[w_idx])
        _ = np.asarray(renderer.render_to_image(), dtype=np.uint8).copy()
        time.sleep(0.03)

    images: list[np.ndarray] = []
    prev_img: np.ndarray | None = None
    try:
        for idx, w2c_cv in enumerate(w2c_list):
            img = None
            for attempt in range(10):
                if attempt > 0:
                    time.sleep(0.03 * attempt)
                    if len(w2c_list) > 1:
                        alt_w2c = w2c_list[(idx + attempt) % len(w2c_list)]
                        renderer.setup_camera(intrinsic, alt_w2c)
                        _ = np.asarray(renderer.render_to_image(), dtype=np.uint8).copy()
                renderer.setup_camera(intrinsic, w2c_cv)
                cand = np.asarray(renderer.render_to_image(), dtype=np.uint8).copy()
                is_stale = prev_img is not None and np.array_equal(cand, prev_img)
                is_blank = is_stale or bool(cand.max() == 0) or (
                    not is_black and bool(cand.min() == 255)
                )
                if not is_blank:
                    img = cand
                    break
            if img is None:
                raise RuntimeError(f"Blank/stale frame on pose {idx}")
            prev_img = img
            images.append(img)
    finally:
        renderer.scene.remove_geometry(geom_name)
        del renderer
        gc.collect()

    return images


def _render_with_process_retries(
    ctx: mp.context.BaseContext,
    task: tuple[str, dict, dict, int],
    label: str,
    max_proc_retries: int = 5,
) -> list[np.ndarray]:
    last_err: Exception | None = None
    for attempt in range(1, max_proc_retries + 1):
        try:
            with ctx.Pool(processes=1, maxtasksperchild=1) as pool:
                imgs = pool.apply(_render_worker, (task,))
            time.sleep(0.25)
            return imgs
        except Exception as err:
            last_err = err
            print(f"[Retry {attempt}/{max_proc_retries}] {label}: {err}")
            time.sleep(0.5 * attempt)
    raise RuntimeError(f"Failed rendering {label} after {max_proc_retries} process attempts: {last_err}")


def main():
    c3dgs_df = pd.read_csv(RESULTS_DIR / "c3dgs_metrics.csv")
    df_mpeg = pd.read_csv(RESULTS_DIR / "mpeg_metrics.csv")

    scene_cache = {}
    tasks = []
    valid_rows = []

    for _, row in df_mpeg.iterrows():
        scene = row["scene"]
        rec_ply = ROOT / Path(row["rec_ply"])
        if not rec_ply.exists():
            print(f"[Skip] Missing {rec_ply}")
            continue

        if scene not in scene_cache:
            norm_params, tf_test, gt_files = resolve_gt_paths(GT_DIR / scene)
            w, _ = Image.open(gt_files[0]).size
            scene_cache[scene] = (norm_params, tf_test, gt_files, w)
        norm_params, tf_test, gt_files, res = scene_cache[scene]

        valid_rows.append((row, gt_files))
        tasks.append((str(rec_ply), norm_params, tf_test, res))

    # Pass 1: Isolated OS process per PLY with fresh-process retries
    rendered_imgs = []
    ctx = mp.get_context("spawn")
    for (row, _), task in zip(valid_rows, tasks):
        label = f"{row['scene']} {row['codec']} {row['tier']}"
        imgs = _render_with_process_retries(ctx, task, label)
        print(f"[Rendered MPEG 2D] {label} ({len(imgs)} views)")
        rendered_imgs.append(imgs)

    # Pass 2: Initialize PyTorch CUDA + LPIPS after all Open3D Vulkan processes have exited
    import lpips
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_fn = lpips.LPIPS(net="vgg").to(device).eval()

    mpeg_rows = []
    with torch.no_grad():
        for (row, gt_files), pred_imgs in zip(valid_rows, rendered_imgs):
            psnrs, ssims, lpipss = [], [], []
            for gt_path, pred in zip(gt_files, pred_imgs):
                gt = np.array(Image.open(gt_path).convert("RGB"), dtype=np.uint8, copy=True)
                psnrs.append(peak_signal_noise_ratio(gt, pred, data_range=255))
                ssims.append(structural_similarity(gt, pred, channel_axis=2, data_range=255))

                t_gt = torch.from_numpy(gt).float().permute(2, 0, 1).unsqueeze(0).to(device) / 127.5 - 1.0
                t_pr = torch.from_numpy(pred).float().permute(2, 0, 1).unsqueeze(0).to(device) / 127.5 - 1.0
                lpipss.append(float(lpips_fn(t_gt, t_pr).item()))

            entry = row.drop(labels=["rec_ply"]).to_dict()
            entry["rgb_psnr"] = round(float(np.mean(psnrs)), 4)
            entry["rgb_ssim"] = round(float(np.mean(ssims)), 6)
            entry["rgb_lpips"] = round(float(np.mean(lpipss)), 6)
            mpeg_rows.append(entry)

    out_df = pd.concat([pd.DataFrame(mpeg_rows), c3dgs_df], ignore_index=True)
    out_path = RESULTS_DIR / "final_benchmark.csv"
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved complete benchmark table ({len(out_df)} rows) to {out_path}")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
