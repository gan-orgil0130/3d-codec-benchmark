"""Deterministic multi-view renderer and NeRF/3DGS dataset exporter.

Normalizes each 10-bit point cloud bounding box into the unit sphere centered at
(0, 0, 0), renders 100 orbital camera poses (80 train / 20 test) via Open3D's
offscreen renderer, and writes transforms_train.json, transforms_test.json, and
points3d.ply in a layout directly ingestible by Kerbl et al.'s 3DGS train.py.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import open3d as o3d
from PIL import Image
from plyfile import PlyData, PlyElement

DEFAULT_RADIUS = 2.2
DEFAULT_RESOLUTION = 800
DEFAULT_FOV_DEG = 50.0
DEFAULT_ELEVATIONS_DEG = (0.0, 15.0, 30.0)
DEFAULT_RING_COUNTS = (40, 35, 25)
DEFAULT_NUM_VIEWS = 100
DEFAULT_TEST_STRIDE = 5
DEFAULT_POINT_SIZE = 2.0
RENDER_CHUNK_SIZE = 50


def apply_normalization(
    pcd: o3d.geometry.PointCloud,
    bbox_center: Sequence[float] | np.ndarray,
    scale: float,
) -> tuple[o3d.geometry.PointCloud, dict[str, object]]:
    """Apply an existing (bbox_center, scale) normalization to a point cloud."""
    points = np.asarray(pcd.points, dtype=np.float64)
    if points.size == 0:
        raise ValueError("Input point cloud contains no points.")
    if scale <= 0.0:
        raise ValueError(f"Normalization scale must be positive, got {scale}.")

    center_arr = np.asarray(bbox_center, dtype=np.float64)
    if center_arr.shape != (3,):
        raise ValueError(f"bbox_center must have shape (3,), got {center_arr.shape}.")

    points_norm = (points - center_arr) * float(scale)

    norm_pcd = o3d.geometry.PointCloud()
    norm_pcd.points = o3d.utility.Vector3dVector(points_norm)

    if pcd.has_colors():
        norm_pcd.colors = o3d.utility.Vector3dVector(
            np.asarray(pcd.colors, dtype=np.float64).copy()
        )
    if pcd.has_normals():
        normals = np.asarray(pcd.normals, dtype=np.float64).copy()
        norms = np.linalg.norm(normals, axis=1, keepdims=True)
        valid = norms[:, 0] > 0.0
        normals[valid] /= norms[valid]
        norm_pcd.normals = o3d.utility.Vector3dVector(normals)

    bbox_min = points.min(axis=0)
    bbox_max = points.max(axis=0)
    max_point_radius = float(np.linalg.norm(points_norm, axis=1).max())
    meta = {
        "num_points": int(len(points)),
        "bbox_min": bbox_min.tolist(),
        "bbox_max": bbox_max.tolist(),
        "bbox_center": center_arr.tolist(),
        "bbox_half_diag": 1.0 / float(scale),
        "scale": float(scale),
        "max_normalized_radius": max_point_radius,
    }
    return norm_pcd, meta


def normalize_point_cloud(
    pcd: o3d.geometry.PointCloud,
) -> tuple[o3d.geometry.PointCloud, dict[str, object]]:
    """Normalize a point cloud so its axis-aligned bounding box fits inside the unit sphere."""
    points = np.asarray(pcd.points, dtype=np.float64)
    if points.size == 0:
        raise ValueError("Input point cloud contains no points.")

    bbox_min = points.min(axis=0)
    bbox_max = points.max(axis=0)
    bbox_center = 0.5 * (bbox_min + bbox_max)
    half_diag = 0.5 * float(np.linalg.norm(bbox_max - bbox_min))
    if half_diag <= 0.0:
        raise ValueError("Degenerate point cloud with zero bounding-box diagonal.")

    scale = 1.0 / half_diag
    return apply_normalization(pcd, bbox_center=bbox_center, scale=scale)


def load_norm_params(path: Path) -> dict[str, object]:
    """Load persisted pristine scene normalization parameters from norm_params.json."""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if "bbox_center" not in data or "scale" not in data:
        raise ValueError(f"Missing bbox_center or scale in {path}")
    return data


def write_norm_params(norm_meta: dict[str, object], out_path: Path) -> None:
    """Persist normalization parameters to norm_params.json for downstream reuse."""
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(norm_meta, f, indent=2)


def _normalize_vec(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm <= 1e-12:
        raise ValueError(f"Cannot normalize near-zero vector: {v!r}")
    return v / norm


def look_at_c2w_opengl(
    cam_pos: np.ndarray,
    target: np.ndarray | None = None,
    world_up: np.ndarray | None = None,
) -> np.ndarray:
    """Build a 4x4 OpenGL/NeRF camera-to-world matrix (+X right, +Y up, +Z back)."""
    if target is None:
        target = np.zeros(3, dtype=np.float64)
    if world_up is None:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)

    forward = _normalize_vec(target - cam_pos)
    right_raw = np.cross(forward, world_up)
    if float(np.linalg.norm(right_raw)) < 1e-6:
        fallback_up = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        right_raw = np.cross(forward, fallback_up)

    right = _normalize_vec(right_raw)
    up = _normalize_vec(np.cross(right, forward))
    back = -forward

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = right
    c2w[:3, 1] = up
    c2w[:3, 2] = back
    c2w[:3, 3] = cam_pos
    return c2w


def c2w_opengl_to_opencv_w2c(c2w_gl: np.ndarray) -> np.ndarray:
    """Convert NeRF/OpenGL c2w to OpenCV/Open3D world-to-camera extrinsic matrix."""
    c2w_cv = c2w_gl.copy()
    c2w_cv[:3, 1:3] *= -1.0
    return np.linalg.inv(c2w_cv)


def _compute_ring_counts(num_views: int, num_rings: int) -> list[int]:
    if num_views == DEFAULT_NUM_VIEWS and num_rings == len(DEFAULT_ELEVATIONS_DEG):
        return list(DEFAULT_RING_COUNTS)
    base, rem = divmod(num_views, num_rings)
    return [base + (1 if i < rem else 0) for i in range(num_rings)]


def sample_orbital_poses(
    pose_mode: str = "rings",
    num_views: int = DEFAULT_NUM_VIEWS,
    radius: float = DEFAULT_RADIUS,
    elevations_deg: Sequence[float] = DEFAULT_ELEVATIONS_DEG,
) -> list[dict[str, object]]:
    """Sample deterministic orbital camera poses around the origin (Y-up world)."""
    poses: list[dict[str, object]] = []

    if pose_mode == "rings":
        counts = _compute_ring_counts(num_views, len(elevations_deg))
        num_rings = len(elevations_deg)
        for ring_idx, (el_deg, n_ring) in enumerate(zip(elevations_deg, counts)):
            if n_ring <= 0:
                continue
            el_rad = math.radians(el_deg)
            stagger = ring_idx / num_rings
            for k in range(n_ring):
                az_rad = 2.0 * math.pi * (k + stagger) / n_ring
                cam_pos = radius * np.array(
                    [
                        math.cos(el_rad) * math.sin(az_rad),
                        math.sin(el_rad),
                        math.cos(el_rad) * math.cos(az_rad),
                    ],
                    dtype=np.float64,
                )
                poses.append(
                    {
                        "pose_id": len(poses),
                        "c2w": look_at_c2w_opengl(cam_pos),
                    }
                )
    elif pose_mode == "fibonacci":
        golden_angle = math.pi * (3.0 - math.sqrt(5.0))
        for i in range(num_views):
            y = 1.0 - (2.0 * i + 1.0) / num_views
            r_xz = math.sqrt(max(0.0, 1.0 - y * y))
            theta = golden_angle * i
            cam_pos = radius * np.array(
                [r_xz * math.cos(theta), y, r_xz * math.sin(theta)],
                dtype=np.float64,
            )
            poses.append(
                {
                    "pose_id": len(poses),
                    "c2w": look_at_c2w_opengl(cam_pos),
                }
            )
    else:
        raise ValueError(f"Unsupported pose_mode: {pose_mode!r}")

    return poses


def split_train_test_poses(
    poses: Sequence[dict[str, object]],
    test_stride: int = DEFAULT_TEST_STRIDE,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Deterministically split poses into train (80%) and held-out test (20%)."""
    train_poses: list[dict[str, object]] = []
    test_poses: list[dict[str, object]] = []
    for idx, pose in enumerate(poses):
        if idx % test_stride == 0:
            test_poses.append(pose)
        else:
            train_poses.append(pose)
    return train_poses, test_poses


def write_points3d_ply(pcd: o3d.geometry.PointCloud, out_path: Path) -> None:
    """Write points3d.ply with x, y, z, nx, ny, nz, red, green, blue for 3DGS fetchPly."""
    points = np.asarray(pcd.points, dtype=np.float32)
    n_pts = len(points)

    if pcd.has_normals():
        normals = np.asarray(pcd.normals, dtype=np.float32)
    else:
        normals = np.zeros((n_pts, 3), dtype=np.float32)

    if pcd.has_colors():
        colors = np.clip(
            np.round(np.asarray(pcd.colors, dtype=np.float64) * 255.0), 0.0, 255.0
        ).astype(np.uint8)
    else:
        colors = np.full((n_pts, 3), 128, dtype=np.uint8)

    dtype = [
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
        ("nx", "f4"),
        ("ny", "f4"),
        ("nz", "f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
    ]
    elements = np.empty(n_pts, dtype=dtype)
    elements["x"] = points[:, 0]
    elements["y"] = points[:, 1]
    elements["z"] = points[:, 2]
    elements["nx"] = normals[:, 0]
    elements["ny"] = normals[:, 1]
    elements["nz"] = normals[:, 2]
    elements["red"] = colors[:, 0]
    elements["green"] = colors[:, 1]
    elements["blue"] = colors[:, 2]

    vertex_el = PlyElement.describe(elements, "vertex")
    PlyData([vertex_el], text=False).write(str(out_path))


def create_renderer(
    resolution: int,
    white_background: bool = False,
) -> o3d.visualization.rendering.OffscreenRenderer:
    """Create and configure an Open3D OffscreenRenderer without tone-mapping distortion."""
    renderer = o3d.visualization.rendering.OffscreenRenderer(resolution, resolution)
    bg = [1.0, 1.0, 1.0, 1.0] if white_background else [0.0, 0.0, 0.0, 1.0]
    renderer.scene.set_background(bg)
    renderer.scene.show_skybox(False)
    renderer.scene.view.set_post_processing(False)
    return renderer


def _render_color_batch(
    pcd: o3d.geometry.PointCloud,
    material: o3d.visualization.rendering.MaterialRecord,
    resolution: int,
    intrinsic: o3d.camera.PinholeCameraIntrinsic,
    poses: Sequence[dict[str, object]],
    bg_rgba: list[float],
    max_retries: int = 10,
) -> list[np.ndarray]:
    """Render poses in chunked OffscreenRenderer instances to avoid Filament frame-limit stalls."""
    is_black = bg_rgba[0] == 0.0
    images: list[np.ndarray] = []

    for chunk_start in range(0, len(poses), RENDER_CHUNK_SIZE):
        chunk = poses[chunk_start : chunk_start + RENDER_CHUNK_SIZE]
        renderer = create_renderer(
            resolution=resolution,
            white_background=not is_black,
        )
        geom_name = "normalized_cloud"
        renderer.scene.add_geometry(geom_name, pcd, material)
        renderer.setup_camera(intrinsic, c2w_opengl_to_opencv_w2c(chunk[0]["c2w"]))
        _ = renderer.render_to_image()

        prev_img: np.ndarray | None = None
        for local_idx, pose in enumerate(chunk):
            w2c_cv = c2w_opengl_to_opencv_w2c(pose["c2w"])
            renderer.setup_camera(intrinsic, w2c_cv)
            img = np.asarray(renderer.render_to_image(), dtype=np.uint8).copy()
            is_stale = prev_img is not None and np.array_equal(img, prev_img)
            is_blank = is_stale or bool(img.max() == 0) or (
                not is_black and bool(img.min() == 255)
            )
            if is_blank:
                for attempt in range(max_retries):
                    time.sleep(0.02 * (attempt + 1))
                    if len(chunk) > 1:
                        alt_pose = chunk[(local_idx + attempt + 1) % len(chunk)]
                        renderer.setup_camera(
                            intrinsic, c2w_opengl_to_opencv_w2c(alt_pose["c2w"])
                        )
                        _ = renderer.render_to_image()
                    renderer.setup_camera(intrinsic, w2c_cv)
                    img = np.asarray(
                        renderer.render_to_image(), dtype=np.uint8
                    ).copy()
                    is_stale = prev_img is not None and np.array_equal(img, prev_img)
                    is_blank = is_stale or bool(img.max() == 0) or (
                        not is_black and bool(img.min() == 255)
                    )
                    if not is_blank:
                        break
                else:
                    renderer.scene.remove_geometry(geom_name)
                    del renderer
                    gc.collect()
                    raise RuntimeError(
                        "Open3D failed to produce a non-blank render for pose "
                        f"{chunk_start + local_idx} after {max_retries} attempts."
                    )
            prev_img = img
            images.append(img)

        renderer.scene.remove_geometry(geom_name)
        del renderer
        gc.collect()

    return images


def _compose_rgba(
    img_black: np.ndarray,
    img_white: np.ndarray,
    white_background: bool,
) -> np.ndarray:
    """Recover anti-aliased RGBA from black- and white-background renders."""
    b = img_black.astype(np.float32)
    w = img_white.astype(np.float32)
    alpha_f = np.clip(1.0 - np.mean(w - b, axis=-1) / 255.0, 0.0, 1.0)
    alpha_u8 = np.round(alpha_f * 255.0).astype(np.uint8)

    fg_mask = alpha_f > (0.5 / 255.0)
    rgb = np.full_like(img_black, 255 if white_background else 0, dtype=np.uint8)
    if np.any(fg_mask):
        unpremul = np.zeros_like(b)
        unpremul[fg_mask] = b[fg_mask] / alpha_f[fg_mask, None]
        rgb[fg_mask] = np.clip(np.round(unpremul[fg_mask]), 0.0, 255.0).astype(
            np.uint8
        )

    return np.dstack((rgb, alpha_u8))


def composite_onto_black(rgba: np.ndarray) -> np.ndarray:
    """Composite an RGBA uint8 image onto black [0, 0, 0] matching 3DGS white_background=False."""
    rgb = rgba[:, :, :3].astype(np.float32)
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    return np.clip(np.round(rgb * alpha), 0.0, 255.0).astype(np.uint8)


def render_scene(
    input_ply: Path,
    output_dir: Path,
    *,
    resolution: int = DEFAULT_RESOLUTION,
    fov_deg: float = DEFAULT_FOV_DEG,
    radius: float = DEFAULT_RADIUS,
    num_views: int = DEFAULT_NUM_VIEWS,
    pose_mode: str = "rings",
    elevations_deg: Sequence[float] = DEFAULT_ELEVATIONS_DEG,
    point_size: float = DEFAULT_POINT_SIZE,
    white_background: bool = False,
    norm_params_path: Path | None = None,
) -> dict[str, object]:
    """Normalize one PLY, render train/test splits, and export transforms + points3d.ply."""
    raw_pcd = o3d.io.read_point_cloud(str(input_ply))
    if norm_params_path is not None:
        loaded_params = load_norm_params(norm_params_path)
        norm_pcd, norm_meta = apply_normalization(
            raw_pcd,
            bbox_center=loaded_params["bbox_center"],
            scale=float(loaded_params["scale"]),
        )
        norm_meta["norm_params_source"] = str(norm_params_path)
    else:
        norm_pcd, norm_meta = normalize_point_cloud(raw_pcd)

    norm_meta["background_rgb"] = [255, 255, 255] if white_background else [0, 0, 0]

    output_dir.mkdir(parents=True, exist_ok=True)
    write_norm_params(norm_meta, output_dir / "norm_params.json")
    write_points3d_ply(norm_pcd, output_dir / "points3d.ply")

    poses = sample_orbital_poses(
        pose_mode=pose_mode,
        num_views=num_views,
        radius=radius,
        elevations_deg=elevations_deg,
    )
    train_poses, test_poses = split_train_test_poses(poses)

    fov_rad = math.radians(fov_deg)
    focal = 0.5 * resolution / math.tan(0.5 * fov_rad)
    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        resolution, resolution, focal, focal, resolution / 2.0, resolution / 2.0
    )

    material = o3d.visualization.rendering.MaterialRecord()
    material.shader = "defaultUnlit"
    material.point_size = point_size

    ordered_poses = train_poses + test_poses
    bg_rgba = [1.0, 1.0, 1.0, 1.0] if white_background else [0.0, 0.0, 0.0, 1.0]
    renders = _render_color_batch(
        norm_pcd,
        material,
        resolution,
        intrinsic,
        ordered_poses,
        bg_rgba,
    )

    split_slices = (
        ("train", train_poses, 0, len(train_poses)),
        ("test", test_poses, len(train_poses), len(ordered_poses)),
    )

    for split_name, split_poses, start_idx, end_idx in split_slices:
        split_dir = output_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)

        frames = []
        for idx, pose in enumerate(split_poses):
            global_idx = start_idx + idx
            img = renders[global_idx]
            if img.max() == 0 or (white_background and img.min() == 255):
                raise RuntimeError(
                    f"Blank render detected for {input_ply.name} {split_name}[{idx}]"
                )

            stem = f"r_{idx:03d}"
            Image.fromarray(img, mode="RGB").save(split_dir / f"{stem}.png")

            frames.append(
                {
                    "file_path": f"./{split_name}/{stem}",
                    "transform_matrix": pose["c2w"].tolist(),
                }
            )

        transforms_payload = {
            "camera_angle_x": fov_rad,
            "frames": frames,
        }
        with (output_dir / f"transforms_{split_name}.json").open(
            "w", encoding="utf-8"
        ) as f:
            json.dump(transforms_payload, f, indent=2)

    return {
        "input_ply": str(input_ply),
        "output_dir": str(output_dir),
        "train_views": len(train_poses),
        "test_views": len(test_poses),
        **norm_meta,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Normalize 10-bit point cloud(s) and render deterministic NeRF/3DGS "
            "multi-view datasets."
        )
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        default=Path("data/canonical_frames/loot_vox10_1200.ply"),
        help="Path to a .ply file or directory of .ply files.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help=(
            "Output dataset directory (for single .ply) or parent directory "
            "(for directory input). Defaults to data/gt_views/<stem>."
        ),
    )
    parser.add_argument("--resolution", type=int, default=DEFAULT_RESOLUTION)
    parser.add_argument("--fov", type=float, default=DEFAULT_FOV_DEG)
    parser.add_argument("--radius", type=float, default=DEFAULT_RADIUS)
    parser.add_argument("--num-views", type=int, default=DEFAULT_NUM_VIEWS)
    parser.add_argument(
        "--pose-mode",
        choices=("rings", "fibonacci"),
        default="rings",
        help="Orbital pose sampling mode (default: rings at 0, 15, 30 deg).",
    )
    parser.add_argument(
        "--elevations",
        type=float,
        nargs="+",
        default=list(DEFAULT_ELEVATIONS_DEG),
        help="Elevation angles in degrees when --pose-mode=rings.",
    )
    parser.add_argument("--point-size", type=float, default=DEFAULT_POINT_SIZE)
    parser.add_argument(
        "--white-background",
        action="store_true",
        help=(
            "Render onto a white background instead of black (keep unset for "
            "default black [0, 0, 0] compositing matching 3DGS white_background=False)."
        ),
    )
    parser.add_argument(
        "--norm-params",
        type=Path,
        default=None,
        help=(
            "Optional path to a pristine scene's norm_params.json; when set, "
            "applies its (bbox_center, scale) instead of re-normalizing."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    input_path: Path = args.input

    if input_path.is_file():
        ply_files = [input_path]
        single_mode = True
    elif input_path.is_dir():
        ply_files = sorted(input_path.glob("*.ply"))
        single_mode = False
        if not ply_files:
            raise FileNotFoundError(f"No .ply files found in directory: {input_path}")
    else:
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    for ply_file in ply_files:
        if args.output is None:
            out_dir = Path("data/gt_views") / ply_file.stem
        elif single_mode:
            out_dir = args.output
        else:
            out_dir = args.output / ply_file.stem

        summary = render_scene(
            ply_file,
            out_dir,
            resolution=args.resolution,
            fov_deg=args.fov,
            radius=args.radius,
            num_views=args.num_views,
            pose_mode=args.pose_mode,
            elevations_deg=args.elevations,
            point_size=args.point_size,
            white_background=args.white_background,
            norm_params_path=args.norm_params,
        )
        print(
            f"[OK] {ply_file.name} -> {out_dir} | "
            f"pts={summary['num_points']} max_r={summary['max_normalized_radius']:.6f} | "
            f"train={summary['train_views']} test={summary['test_views']}"
        )


if __name__ == "__main__":
    main()
