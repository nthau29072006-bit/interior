"""Subprocess worker running inside triposr-env to cache and render 3D product views.

Avoids dependency/VRAM conflicts with the main Streamlit .venv while delivering
geometrically consistent, exact-angle RGBA renders of any catalog product.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

SCRIPT_DIR = Path(__file__).resolve().parent
AI_SERVICE_DIR = SCRIPT_DIR.parents[1]
TSR_DIR = AI_SERVICE_DIR / "third_party" / "TripoSR-main"
if str(TSR_DIR) not in sys.path:
    sys.path.insert(0, str(TSR_DIR))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from tsr.system import TSR
from tsr.utils import get_ray_directions, get_rays, rays_intersect_bbox, resize_foreground

MODEL_CACHE_DIR = AI_SERVICE_DIR.parent / "output" / "3d_models"
_SURFACE_CATEGORIES = {"coffee_table", "table", "storage"}
_SEATING_CATEGORIES = {"chair", "sofa"}
_SCHEMA_VERSION = 4


def remove_studio_background(image: Image.Image) -> Image.Image:
    """Offline studio-background + enclosed-hole + soft floor-shadow removal.

    Handles:
      - Open-frame metal/wood tables (enclosed white holes under tabletop & between legs)
      - Lift-top tables & open TV shelves (enclosed white strips inside body)
      - Slatted wooden shelves (many small enclosed white gaps)
      - Light beige/marble/cement furniture (strict chroma + texture protection)
    """
    if image.mode == "RGBA":
        rgba_arr = np.asarray(image)
        if int(rgba_arr[:, :, 3].min()) < 200:
            return image

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]

    border = np.concatenate([rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0).astype(np.float32)
    bg_color = np.median(border, axis=0)
    bg_luma = float(bg_color.mean())
    bg_sat = float(bg_color.max() - bg_color.min())

    # If the photo isn't on a fairly uniform studio background, don't flood-fill blindly.
    border_std = float(np.std(np.linalg.norm(border - bg_color[None, :], axis=1)))
    if border_std > 35.0 and bg_luma < 185.0:
        alpha = np.full((h, w), 255, dtype=np.uint8)
        return Image.fromarray(np.dstack([rgb, alpha]), mode="RGBA")

    rgb_f = rgb.astype(np.float32)
    diff = np.linalg.norm(rgb_f - bg_color[None, None, :], axis=2)
    sat = rgb_f.max(axis=2) - rgb_f.min(axis=2)
    luma = rgb_f.mean(axis=2)
    bg_rb = float(bg_color[0] - bg_color[2])
    rb_diff = np.abs((rgb_f[:, :, 0] - rgb_f[:, :, 2]) - bg_rb)

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    grad_smooth = cv2.GaussianBlur(grad, (3, 3), 0)

    mean_local = cv2.blur(gray, (5, 5))
    sq_local = cv2.blur(gray * gray, (5, 5))
    local_std = np.sqrt(np.maximum(sq_local - mean_local * mean_local, 0.0))

    ys = np.arange(h)[:, None]
    is_light_studio = (bg_sat < 16.0) and (bg_luma > 215.0)

    if is_light_studio:
        # 1) Definite studio background seeds: ultra-close to border color, flat, achromatic
        pure_bg = (
            (diff < 7.5)
            & (sat <= bg_sat + 2.5)
            & (rb_diff < 2.5)
            & (local_std < 3.5)
        )
        # Border-connected exterior background (tight chroma gate protects beige/stone furniture)
        ext_candidate = pure_bg | (
            (diff < 18.0)
            & (sat <= bg_sat + 3.0)
            & (rb_diff < 3.0)
            & (grad_smooth < 10.0)
            & (local_std < 3.5)
        )
        floor_shadow = (
            (ys > int(h * 0.56))
            & (sat <= bg_sat + 2.5)
            & (rb_diff < 2.5)
            & (luma > 165.0)
            & (grad_smooth < 12.0)
            & (local_std < 3.5)
        )
        ext_walkable = (ext_candidate | floor_shadow).astype(np.uint8)
        _, ext_labels = cv2.connectedComponents(ext_walkable, connectivity=4)
        border_labels = set(
            np.unique(np.concatenate([ext_labels[0, :], ext_labels[-1, :], ext_labels[:, 0], ext_labels[:, -1]]))
        )
        border_labels.discard(0)
        bg_mask = np.isin(ext_labels, list(border_labels))

        # 2) Enclosed pure studio-background holes INSIDE furniture frames/slats/shelves,
        #    grown into adjacent smooth neutral studio floor shadows (e.g. inside metal table frames).
        if bg_sat <= 5.0 and bg_luma >= 228.0:
            hole_seeds = pure_bg & (~bg_mask)
            # Only grow inside flat achromatic studio/shadow pixels (strict sat<=bg_sat+2.5 protects
            # white cement/marble/beige fabric whose sat is >= 6).
            hole_growable = hole_seeds | (
                (sat <= bg_sat + 2.5)
                & (rb_diff < 2.5)
                & (luma >= 182.0)
                & (luma <= bg_luma + 4.0)
                & (grad_smooth < 16.0)
                & (local_std < 4.5)
            )
            num_h, h_labels, h_stats, _ = cv2.connectedComponentsWithStats(
                hole_growable.astype(np.uint8), connectivity=4
            )
            # Seed labels: any component that actually contains pure studio background pixels
            seed_labels = set(np.unique(h_labels[hole_seeds]))
            seed_labels.discard(0)
            if seed_labels:
                # Clear components seeded by exact studio bg pixels (ignore tiny <8px compression noise)
                valid_seeds = [
                    lbl for lbl in seed_labels if int(h_stats[lbl, cv2.CC_STAT_AREA]) >= 8
                ]
                if valid_seeds:
                    bg_mask |= np.isin(h_labels, valid_seeds)

            # Also clear isolated neutral floor-shadow rectangles inside open table bases
            # (e.g. the bottom frame of table_2 / table_5 where dark bars enclose a slightly shaded floor).
            dark_edge = (luma < 140.0) & (grad_smooth > 20.0)
            if np.any(dark_edge):
                shadow_only = (
                    (ys > int(h * 0.20))
                    & (~bg_mask)
                    & (sat <= bg_sat + 2.5)
                    & (rb_diff < 2.5)
                    & (luma >= 195.0)
                    & (local_std < 3.5)
                )
                num_s, s_labels, s_stats, _ = cv2.connectedComponentsWithStats(
                    shadow_only.astype(np.uint8), connectivity=4
                )
                for sl in range(1, num_s):
                    area = int(s_stats[sl, cv2.CC_STAT_AREA])
                    if area < 40:
                        continue
                    comp = s_labels == sl
                    # Inspect the enclosing frame bars just past any 1-2px anti-aliased transition
                    ring = (cv2.dilate(comp.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0) & (~(cv2.dilate(comp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)) & (~bg_mask)
                    if ring.any() and float(np.mean(luma[ring] < 160.0)) > 0.55:
                        bg_mask |= comp
    else:
        walkable = (diff < 18.0).astype(np.uint8)
        _, labels = cv2.connectedComponents(walkable, connectivity=4)
        border_labels = set(
            np.unique(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]))
        )
        border_labels.discard(0)
        bg_mask = np.isin(labels, list(border_labels))

    fg_mask = (~bg_mask).astype(np.uint8) * 255

    # Remove tiny leftover neutral bright-gray shadow slivers directly touching feet
    if is_light_studio:
        fg_ys = np.where(fg_mask > 0)[0]
        if fg_ys.size > 0:
            fg_bot = int(fg_ys.max())
            fg_top = int(fg_ys.min())
            foot_zone = ys > (fg_bot - max(8, int((fg_bot - fg_top) * 0.08)))
            white_sliver = (
                foot_zone
                & (fg_mask > 0)
                & (sat <= bg_sat + 3.0)
                & (rb_diff < 3.0)
                & (luma > 175.0)
                & (grad < 45.0)
            )
            fg_mask[white_sliver] = 0

    # Keep only significant foreground components
    num_fg, fg_labels, stats, _ = cv2.connectedComponentsWithStats((fg_mask > 0).astype(np.uint8), connectivity=8)
    clean_fg = np.zeros_like(fg_mask)
    min_area = max(16, int(h * w * 0.00025))
    for lbl in range(1, num_fg):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            clean_fg[fg_labels == lbl] = 255

    # Fall back to original if cutout somehow erased too much
    if float(np.mean(clean_fg > 0)) < 0.03:
        clean_fg = np.full((h, w), 255, dtype=np.uint8)

    alpha = cv2.GaussianBlur(clean_fg, (3, 3), 0.5)
    return Image.fromarray(np.dstack([rgb, alpha]), mode="RGBA")


def _prepare_conditioning_image(image_path: Path, foreground_ratio: float = 0.85) -> Image.Image:
    raw = Image.open(image_path)
    rgba = remove_studio_background(raw)
    fg = resize_foreground(rgba, foreground_ratio)
    arr = np.asarray(fg, dtype=np.float32) / 255.0
    alpha = arr[:, :, 3:4]
    comp = arr[:, :, :3] * alpha + (1.0 - alpha) * 0.5
    return Image.fromarray(np.clip(comp * 255.0, 0, 255).astype(np.uint8), mode="RGB")


def _load_model(device: str, chunk_size: int = 4096) -> TSR:
    model = TSR.from_pretrained(
        "stabilityai/TripoSR",
        config_name="config.yaml",
        weight_name="model.ckpt",
    )
    model.renderer.set_chunk_size(chunk_size)
    model.to(device)
    model.eval()
    return model


def _rodrigues_align_to_z(normal: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation matrix R such that R @ normal = [0, 0, 1]."""
    n = normal.astype(np.float64)
    n /= max(float(np.linalg.norm(n)), 1e-8)
    if n[2] < 0:
        n = -n
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    v = np.cross(n, z_axis)
    c = float(np.dot(n, z_axis))
    s = float(np.linalg.norm(v))
    if s < 1e-6:
        return np.eye(3, dtype=np.float32)
    K = np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)
    R = np.eye(3, dtype=np.float64) + K + (K @ K) * ((1.0 - c) / (s * s))
    return R.astype(np.float32)


def _ransac_horizontal_plane(
    pts: np.ndarray,
    tol: float = 0.032,
    iters: int = 420,
    seed: int = 42,
    max_tilt_cos: float = 0.78,
) -> tuple[np.ndarray, float]:
    """Fit dominant near-horizontal plane normal pointing toward +Z via RANSAC + SVD."""
    rng = np.random.default_rng(seed)
    n_pts = len(pts)
    if n_pts < 8:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32), 0.0
    best_inliers = np.zeros(n_pts, dtype=bool)
    for _ in range(iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = pts[idx]
        n = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(n))
        if norm < 1e-6:
            continue
        n /= norm
        if abs(n[2]) < max_tilt_cos:
            continue
        inliers = np.abs((pts - p0) @ n) < tol
        if int(inliers.sum()) > int(best_inliers.sum()):
            best_inliers = inliers
    inlier_ratio = float(best_inliers.mean())
    if int(best_inliers.sum()) < 8:
        return np.array([0.0, 0.0, 1.0], dtype=np.float32), 0.0
    in_pts = pts[best_inliers]
    _, _, vt = np.linalg.svd(in_pts - in_pts.mean(axis=0), full_matrices=False)
    normal = vt[-1]
    if normal[2] < 0:
        normal = -normal
    return normal.astype(np.float32), inlier_ratio


def _estimate_canonical_frame(
    model: TSR,
    scene_code: torch.Tensor,
    category: str = "",
) -> dict:
    """Compute leveling rotation, recentered origin, front azimuth, and shape aspect.

    Works universally across all furniture categories:
      - tables / coffee_tables / storage: RANSAC levels the flat top plane to remove
        studio pitch; 2D PCA aligns minor axis (front normal) perpendicular to long side.
      - chairs / sofas: computes (seat_xy - backrest_xy) front vector + optional base leveling.
      - lamps / decor: keeps clean upright frame and detects directional asymmetry if any.
    """
    cat = category.lower()
    device = scene_code.device
    radius = float(model.renderer.cfg.radius)
    grid_n = 64
    lin = torch.linspace(-radius, radius, grid_n, device=device)
    gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
    pts = torch.stack([gx, gy, gz], dim=-1).view(-1, 3)

    with torch.no_grad():
        density = model.renderer.query_triplane(model.decoder, pts, scene_code)["density_act"]
    occ = density.view(grid_n, grid_n, grid_n).cpu().numpy() > 20.0
    ix, iy, iz = np.where(occ)
    if len(ix) < 60:
        return {
            "R_level": np.eye(3, dtype=np.float32).tolist(),
            "center_orig": [0.0, 0.0, 0.0],
            "front_azimuth_deg": 0.0,
            "aspect": 1.0,
            "tilt_deg": 0.0,
            "is_directional": False,
        }

    lin_np = lin.cpu().numpy()
    all_pts = np.stack([lin_np[ix], lin_np[iy], lin_np[iz]], axis=1)

    # 1) Level tilted studio reconstructions onto true horizontal floor plane
    R_level = np.eye(3, dtype=np.float32)
    tilt_deg = 0.0
    if cat in _SURFACE_CATEGORIES:
        # Highest occupied voxel per (ix, iy) column captures the flat tabletop/cabinet top
        top_z_grid = np.full((grid_n, grid_n), -1, dtype=np.int32)
        np.maximum.at(top_z_grid, (ix, iy), iz)
        tx, ty = np.where(top_z_grid >= 0)
        top_pts = np.stack([lin_np[tx], lin_np[ty], lin_np[top_z_grid[tx, ty]]], axis=1)
        normal, inlier_ratio = _ransac_horizontal_plane(top_pts, tol=0.032, iters=420, seed=42)
        cand_tilt = math.degrees(math.acos(float(np.clip(normal[2], -1.0, 1.0))))
        if inlier_ratio >= 0.42 and cand_tilt <= 28.0:
            R_level = _rodrigues_align_to_z(normal)
            tilt_deg = round(cand_tilt, 2)
    elif cat in {"lamp", "decor"}:
        # For flat-bottom lamps/decor, gently level only if a very strong bottom plane is found
        bot_z_grid = np.full((grid_n, grid_n), grid_n, dtype=np.int32)
        np.minimum.at(bot_z_grid, (ix, iy), iz)
        bx, by = np.where(bot_z_grid < grid_n)
        bot_pts = np.stack([lin_np[bx], lin_np[by], lin_np[bot_z_grid[bx, by]]], axis=1)
        z_lo = float(np.percentile(bot_pts[:, 2], 45))
        base_pts = bot_pts[bot_pts[:, 2] <= z_lo]
        if len(base_pts) >= 25:
            normal, inlier_ratio = _ransac_horizontal_plane(base_pts, tol=0.025, iters=250, seed=7)
            cand_tilt = math.degrees(math.acos(float(np.clip(normal[2], -1.0, 1.0))))
            if inlier_ratio >= 0.65 and 2.0 <= cand_tilt <= 18.0:
                R_level = _rodrigues_align_to_z(normal)
                tilt_deg = round(cand_tilt, 2)

    lvl_pts = all_pts @ R_level.T
    center_lvl = 0.5 * (lvl_pts.min(axis=0) + lvl_pts.max(axis=0))
    center_orig = (R_level.T @ center_lvl).astype(np.float32)

    lz = lvl_pts[:, 2]
    z_min, z_max = float(lz.min()), float(lz.max())
    z_span = max(z_max - z_min, 1e-5)
    z_norm = (lz - z_min) / z_span

    front_az = 0.0
    aspect = 1.0
    is_directional = False

    if cat in _SEATING_CATEGORIES:
        # Backrest (top 28%) vs seat/mid (38%..62%) points straight out the seat front!
        top_mask = z_norm >= 0.72
        mid_mask = (z_norm >= 0.38) & (z_norm <= 0.62)
        if int(top_mask.sum()) >= 15 and int(mid_mask.sum()) >= 15:
            back_xy = lvl_pts[top_mask, :2].mean(axis=0)
            mid_xy = lvl_pts[mid_mask, :2].mean(axis=0)
            fvec = mid_xy - back_xy
            if math.hypot(float(fvec[0]), float(fvec[1])) >= 0.02 * z_span:
                front_az = math.degrees(math.atan2(float(fvec[1]), float(fvec[0]))) % 360.0
                is_directional = True
        # Also compute aspect for diagnostics
        xy = lvl_pts[z_norm >= 0.35, :2]
        if len(xy) >= 20:
            xy_c = xy - xy.mean(axis=0, keepdims=True)
            _, eigvecs = np.linalg.eigh(np.cov(xy_c.T))
            maj_l = float(np.percentile(xy_c @ eigvecs[:, 1], 97) - np.percentile(xy_c @ eigvecs[:, 1], 3))
            min_l = float(np.percentile(xy_c @ eigvecs[:, 0], 97) - np.percentile(xy_c @ eigvecs[:, 0], 3))
            aspect = maj_l / max(min_l, 1e-5)
    elif cat in _SURFACE_CATEGORIES:
        # 2D PCA on upper body gives long axis (major) and front normal (minor)
        body_mask = z_norm >= 0.45
        xy = lvl_pts[body_mask, :2]
        if len(xy) >= 20:
            xy_c = xy - xy.mean(axis=0, keepdims=True)
            _, eigvecs = np.linalg.eigh(np.cov(xy_c.T))
            major_vec = eigvecs[:, 1]
            minor_vec = eigvecs[:, 0]
            maj_l = float(np.percentile(xy_c @ major_vec, 97) - np.percentile(xy_c @ major_vec, 3))
            min_l = float(np.percentile(xy_c @ minor_vec, 97) - np.percentile(xy_c @ minor_vec, 3))
            aspect = maj_l / max(min_l, 1e-5)
            # Choose the side of minor_vec closest to the photographed camera (+X)
            if minor_vec[0] < 0:
                minor_vec = -minor_vec
            if aspect >= 1.22:
                front_az = math.degrees(math.atan2(float(minor_vec[1]), float(minor_vec[0]))) % 360.0
                is_directional = True
            else:
                front_az = 0.0
                is_directional = False
    else:
        # Lamps / decor: check if elongated horizontally so directional pieces can face the room
        xy = lvl_pts[z_norm >= 0.25, :2]
        if len(xy) >= 20:
            xy_c = xy - xy.mean(axis=0, keepdims=True)
            _, eigvecs = np.linalg.eigh(np.cov(xy_c.T))
            maj_l = float(np.percentile(xy_c @ eigvecs[:, 1], 97) - np.percentile(xy_c @ eigvecs[:, 1], 3))
            min_l = float(np.percentile(xy_c @ eigvecs[:, 0], 97) - np.percentile(xy_c @ eigvecs[:, 0], 3))
            aspect = maj_l / max(min_l, 1e-5)
            is_directional = aspect >= 1.25
        front_az = 0.0

    return {
        "R_level": np.round(R_level, 6).tolist(),
        "center_orig": np.round(center_orig, 6).tolist(),
        "front_azimuth_deg": round(float(front_az), 2),
        "aspect": round(float(aspect), 3),
        "tilt_deg": round(float(tilt_deg), 2),
        "is_directional": bool(is_directional),
    }


def _get_camera_rays(
    azimuth_deg: float,
    elevation_deg: float,
    camera_distance: float,
    fovy_deg: float,
    height: int,
    width: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    el = math.radians(elevation_deg)
    az = math.radians(azimuth_deg)
    cam_pos = torch.tensor(
        [
            camera_distance * math.cos(el) * math.cos(az),
            camera_distance * math.cos(el) * math.sin(az),
            camera_distance * math.sin(el),
        ],
        dtype=torch.float32,
    )[None, :]
    center = torch.zeros_like(cam_pos)
    up = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)
    lookat = F.normalize(center - cam_pos, dim=-1)
    right = F.normalize(torch.linalg.cross(lookat, up, dim=-1), dim=-1)
    up = F.normalize(torch.linalg.cross(right, lookat, dim=-1), dim=-1)

    c2w3x4 = torch.cat([torch.stack([right, up, -lookat], dim=-1), cam_pos[:, :, None]], dim=-1)
    c2w = torch.cat([c2w3x4, torch.zeros_like(c2w3x4[:, :1])], dim=1)
    c2w[:, 3, 3] = 1.0

    fovy = math.radians(fovy_deg)
    focal = 0.5 * height / math.tan(0.5 * fovy)
    dirs = get_ray_directions(H=height, W=width, focal=1.0)[None, :, :, :]
    dirs[:, :, :, :2] = dirs[:, :, :, :2] / focal
    rays_o, rays_d = get_rays(dirs, c2w, keepdim=True, normalize=True)
    return rays_o[0].to(device), rays_d[0].to(device)


def _render_rgba_view(
    model: TSR,
    scene_code: torch.Tensor,
    azimuth_deg: float,
    elevation_deg: float,
    size: int = 384,
    camera_distance: float = 1.98,
    fovy_deg: float = 38.0,
    R_level: np.ndarray | None = None,
    center_orig: np.ndarray | None = None,
) -> Image.Image:
    """Volume-render a crisp unpremultiplied RGBA view in the leveled canonical 3D frame."""
    renderer = model.renderer
    rays_o_lvl, rays_d_lvl = _get_camera_rays(
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        camera_distance=camera_distance,
        fovy_deg=fovy_deg,
        height=size,
        width=size,
        device=scene_code.device,
    )
    rays_shape = rays_o_lvl.shape[:-1]
    if R_level is not None and center_orig is not None:
        R_inv = torch.from_numpy(np.asarray(R_level, dtype=np.float32).T).to(scene_code.device)
        c_orig = torch.from_numpy(np.asarray(center_orig, dtype=np.float32)).to(scene_code.device)
        ro = (rays_o_lvl @ R_inv.T + c_orig).view(-1, 3)
        rd = F.normalize((rays_d_lvl @ R_inv.T).view(-1, 3), dim=-1)
    else:
        ro = rays_o_lvl.view(-1, 3)
        rd = rays_d_lvl.view(-1, 3)
    n_rays = ro.shape[0]

    with torch.no_grad():
        t_near, t_far, rays_valid = rays_intersect_bbox(ro, rd, renderer.cfg.radius)
        t_near, t_far = t_near[rays_valid], t_far[rays_valid]

        t_vals = torch.linspace(0, 1, renderer.cfg.num_samples_per_ray + 1, device=scene_code.device)
        t_mid = (t_vals[:-1] + t_vals[1:]) / 2.0
        z_vals = t_near * (1.0 - t_mid[None]) + t_far * t_mid[None]
        xyz = ro[rays_valid, None, :] + z_vals[..., None] * rd[rays_valid, None, :]

        mlp_out = renderer.query_triplane(model.decoder, xyz, scene_code)
        eps = 1e-10
        deltas = t_vals[1:] - t_vals[:-1]
        alpha_s = 1.0 - torch.exp(-deltas * mlp_out["density_act"][..., 0])
        accum = torch.cat(
            [torch.ones_like(alpha_s[:, :1]), torch.cumprod(1.0 - alpha_s[:, :-1] + eps, dim=-1)],
            dim=-1,
        )
        weights = alpha_s * accum
        comp_rgb_valid = (weights[..., None] * mlp_out["color"]).sum(dim=-2)
        opacity_valid = weights.sum(dim=-1)

        # Unpremultiply RGB by opacity to eliminate any white/gray halo at edges!
        safe_op = opacity_valid.clamp_min(1e-3)[..., None]
        rgb_unprem_valid = torch.where(
            opacity_valid[..., None] > 0.05,
            (comp_rgb_valid / safe_op).clamp(0.0, 1.0),
            torch.zeros_like(comp_rgb_valid),
        )

        rgb = torch.zeros(n_rays, 3, dtype=rgb_unprem_valid.dtype, device=scene_code.device)
        opacity = torch.zeros(n_rays, dtype=opacity_valid.dtype, device=scene_code.device)
        rgb[rays_valid] = rgb_unprem_valid
        opacity[rays_valid] = opacity_valid

        rgb_np = (rgb.view(*rays_shape, 3).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        op_np = opacity.view(*rays_shape).cpu().numpy().clip(0.0, 1.0)

    # Suppress very faint volumetric haze outside the actual solid surface while
    # keeping ultra-thin metal/wood chair legs solid all the way to their foot tips.
    alpha_clean = np.clip((op_np - 0.10) / (0.48 - 0.10), 0.0, 1.0)
    alpha_u8 = (alpha_clean * 255.0).astype(np.uint8)

    # Drop tiny disconnected floating noise specks
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats((alpha_u8 > 32).astype(np.uint8), connectivity=8)
    if num_lbl > 1:
        max_area = int(stats[1:, cv2.CC_STAT_AREA].max())
        keep = np.zeros_like(alpha_u8, dtype=bool)
        for lbl in range(1, num_lbl):
            if stats[lbl, cv2.CC_STAT_AREA] >= max(24, int(max_area * 0.015)):
                keep |= labels == lbl
        alpha_u8 = np.where(keep, alpha_u8, 0).astype(np.uint8)

    # Slightly pull RGB inward across semi-transparent boundary to prevent halo
    if np.any(alpha_u8 > 0):
        rgba = np.dstack([rgb_np, alpha_u8])
        return Image.fromarray(rgba, mode="RGBA")
    return Image.fromarray(np.dstack([rgb_np, np.zeros_like(alpha_u8)]), mode="RGBA")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to JSON job config")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    image_path = Path(cfg["image_path"])
    cache_dir = Path(cfg["cache_dir"])
    category = str(cfg.get("category") or "")
    views = list(cfg.get("views") or [])
    size = int(cfg.get("size") or 384)
    chunk_size = int(cfg.get("chunk_size") or 4096)

    cache_dir.mkdir(parents=True, exist_ok=True)
    scene_codes_path = cache_dir / "scene_codes.pt"
    meta_path = cache_dir / "meta.json"
    input_preview_path = cache_dir / "catalog_input.png"

    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    # Check if all requested views are exact catalog-angle cutouts (no GPU / TripoSR needed!)
    if views and all(bool(v.get("direct_cutout")) for v in views):
        cutout = remove_studio_background(Image.open(image_path))
        cutout.save(cache_dir / "cutout_rgba.png")
        rendered = []
        for req in views:
            out_path = Path(req["output_path"])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cutout.save(out_path)
            rendered.append({"output_path": str(out_path), "mode": "direct_cutout"})
        meta = {
            "source_image": str(image_path),
            "category": category,
            "front_azimuth_deg": 0.0,
            "schema_version": _SCHEMA_VERSION,
        }
        print(json.dumps({"ok": True, "meta": meta, "rendered": rendered, "cache_dir": str(cache_dir)}, ensure_ascii=False))
        return 0

    model = _load_model(device_str, chunk_size=chunk_size)

    need_prepare = (not scene_codes_path.is_file()) or (not meta_path.is_file()) or bool(cfg.get("force_rebuild"))
    if need_prepare:
        cond_img = _prepare_conditioning_image(image_path, foreground_ratio=0.85)
        cond_img.save(input_preview_path)
        with torch.no_grad():
            scene_codes = model([cond_img], device=device_str)
        # Save in float16 (~1 MB per product!)
        torch.save(scene_codes.detach().half().cpu(), scene_codes_path)
        frame = _estimate_canonical_frame(model, scene_codes[0], category=category)
        meta = {
            "source_image": str(image_path),
            "category": category,
            **frame,
            "schema_version": _SCHEMA_VERSION,
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        scene_codes = torch.load(scene_codes_path, map_location=device).float()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("schema_version") != _SCHEMA_VERSION or "R_level" not in meta:
            if int(meta.get("schema_version") or 0) < 3:
                cond_img = _prepare_conditioning_image(image_path, foreground_ratio=0.85)
                cond_img.save(input_preview_path)
                with torch.no_grad():
                    scene_codes = model([cond_img], device=device_str)
                torch.save(scene_codes.detach().half().cpu(), scene_codes_path)
            frame = _estimate_canonical_frame(model, scene_codes[0], category=category)
            meta = {
                "source_image": str(image_path),
                "category": category,
                **frame,
                "schema_version": _SCHEMA_VERSION,
            }
            meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    scene_code = scene_codes[0].to(device)
    front_az = float(meta["front_azimuth_deg"])
    R_level = np.asarray(meta.get("R_level") or np.eye(3), dtype=np.float32)
    center_orig = np.asarray(meta.get("center_orig") or [0.0, 0.0, 0.0], dtype=np.float32)

    rendered = []
    cached_cutout = None
    for req in views:
        out_path = Path(req["output_path"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if req.get("direct_cutout"):
            if cached_cutout is None:
                cached_cutout = remove_studio_background(Image.open(image_path))
                cached_cutout.save(cache_dir / "cutout_rgba.png")
            cached_cutout.save(out_path)
            rendered.append({"output_path": str(out_path), "mode": "direct_cutout"})
            continue
        # Either exact camera azimuth OR desired room-relative yaw (0=facing camera, +90=right, -90=left, 180=away)
        if "azimuth_deg" in req and req["azimuth_deg"] is not None:
            cam_az = float(req["azimuth_deg"]) % 360.0
        else:
            yaw_deg = float(req.get("yaw_deg") or 0.0)
            cam_az = (front_az - yaw_deg) % 360.0
        elev_deg = float(req.get("elevation_deg", 12.0))
        cam_dist = float(req.get("camera_distance") or (2.05 if category.lower() in _SURFACE_CATEGORIES else 1.92))
        rgba = _render_rgba_view(
            model=model,
            scene_code=scene_code,
            azimuth_deg=cam_az,
            elevation_deg=elev_deg,
            size=int(req.get("size") or size),
            camera_distance=cam_dist,
            fovy_deg=float(req.get("fovy_deg") or 38.0),
            R_level=R_level,
            center_orig=center_orig,
        )
        rgba.save(out_path)
        rendered.append({"output_path": str(out_path), "camera_azimuth_deg": round(cam_az, 2), "elevation_deg": elev_deg})

    print(json.dumps({
        "ok": True,
        "meta": meta,
        "rendered": rendered,
        "cache_dir": str(cache_dir),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
