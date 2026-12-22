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
_NON_DIRECTIONAL_CATEGORIES = {"decor", "lamp", "coffee_table"}


def remove_studio_background(image: Image.Image) -> Image.Image:
    """Offline studio-background + soft floor-shadow removal preserving thin legs."""
    if image.mode == "RGBA":
        rgba_arr = np.asarray(image)
        if int(rgba_arr[:, :, 3].min()) < 200:
            # Already has a real alpha channel; trim faint floor haze if present.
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

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    grad_smooth = cv2.GaussianBlur(grad, (5, 5), 0)

    ys = np.arange(h)[:, None]
    is_bg_like = diff < 26.0
    if bg_sat < 22.0 and bg_luma > 200.0:
        is_bg_like = is_bg_like | (
            (sat < 14.0) & (luma > min(bg_luma - 55.0, 210.0)) & (grad_smooth < 18.0)
        )
        # Soft cast shadows under furniture legs in the lower third of studio shots
        is_floor_shadow = (
            (ys > int(h * 0.65)) & (sat < 13.0) & (luma > 155.0) & (grad_smooth < 15.0)
        )
        is_bg_like = is_bg_like | is_floor_shadow

    walkable = is_bg_like.astype(np.uint8)
    _, labels = cv2.connectedComponents(walkable, connectivity=4)
    border_labels = set(
        np.unique(np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]))
    )
    border_labels.discard(0)
    bg_mask = np.isin(labels, list(border_labels))

    fg_mask = (~bg_mask).astype(np.uint8) * 255

    # Remove tiny leftover horizontal bright-gray shadow slivers directly adjacent to feet
    # (neutral color, high luma, very low gradient in bottom 12% of foreground).
    fg_ys = np.where(fg_mask > 0)[0]
    if fg_ys.size > 0:
        fg_bot = int(fg_ys.max())
        fg_top = int(fg_ys.min())
        foot_zone = ys > (fg_bot - max(8, int((fg_bot - fg_top) * 0.08)))
        white_sliver = (
            foot_zone
            & (fg_mask > 0)
            & (bg_sat < 22.0)
            & (bg_luma > 200.0)
            & (sat < 10.0)
            & (luma > 185.0)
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

    alpha = cv2.GaussianBlur(clean_fg, (3, 3), 0.55)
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


def _estimate_front_azimuth(model: TSR, scene_code: torch.Tensor, category: str = "") -> float:
    """Estimate the camera azimuth (deg) that views the product's front straight-on.

    In TripoSR's Z-up frame (x, y, z):
      - Upper occupied voxels correspond to the backrest (for chairs/sofas).
      - Middle occupied voxels correspond to the seat/body.
      - Vector (seat_xy - backrest_xy) points straight outward from the backrest
        toward the seat front, regardless of the catalog photo's capture angle!
    """
    if category.lower() in _NON_DIRECTIONAL_CATEGORIES:
        return 0.0

    device = scene_code.device
    radius = float(model.renderer.cfg.radius)
    grid_n = 56
    lin = torch.linspace(-radius, radius, grid_n, device=device)
    gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
    pts = torch.stack([gx, gy, gz], dim=-1).view(-1, 3)

    with torch.no_grad():
        density = model.renderer.query_triplane(model.decoder, pts, scene_code)["density_act"]
    density_np = density.view(grid_n, grid_n, grid_n).cpu().numpy()

    occupied = density_np > 20.0
    if int(occupied.sum()) < 50:
        return 0.0

    ix, iy, iz = np.where(occupied)
    coords_x = lin.cpu().numpy()[ix]
    coords_y = lin.cpu().numpy()[iy]
    coords_z = lin.cpu().numpy()[iz]

    z_min, z_max = float(coords_z.min()), float(coords_z.max())
    z_span = max(z_max - z_min, 1e-5)
    z_norm = (coords_z - z_min) / z_span

    # Backrest region (top 28%) vs seat/mid region (40%..65%)
    top_mask = z_norm >= 0.72
    mid_mask = (z_norm >= 0.38) & (z_norm <= 0.62)
    if int(top_mask.sum()) < 15 or int(mid_mask.sum()) < 15:
        return 0.0

    back_x = float(coords_x[top_mask].mean())
    back_y = float(coords_y[top_mask].mean())
    mid_x = float(coords_x[mid_mask].mean())
    mid_y = float(coords_y[mid_mask].mean())

    fx = mid_x - back_x
    fy = mid_y - back_y
    if math.hypot(fx, fy) < 0.02 * z_span:
        return 0.0

    # In TripoSR spherical cameras, camera at azimuth `az` looks from (cos az, sin az, 0) inward.
    # So viewing the seat front straight-on puts the camera at azimuth = atan2(fy, fx).
    front_az = math.degrees(math.atan2(fy, fx)) % 360.0
    return round(float(front_az), 2)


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
    camera_distance: float = 1.9,
    fovy_deg: float = 38.0,
) -> Image.Image:
    """Volume-render a crisp unpremultiplied RGBA view directly from TripoSR's triplane."""
    renderer = model.renderer
    rays_o, rays_d = _get_camera_rays(
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        camera_distance=camera_distance,
        fovy_deg=fovy_deg,
        height=size,
        width=size,
        device=scene_code.device,
    )
    rays_shape = rays_o.shape[:-1]
    ro = rays_o.view(-1, 3)
    rd = rays_d.view(-1, 3)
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
    model = _load_model(device_str, chunk_size=chunk_size)

    need_prepare = (not scene_codes_path.is_file()) or (not meta_path.is_file()) or bool(cfg.get("force_rebuild"))
    if need_prepare:
        cond_img = _prepare_conditioning_image(image_path, foreground_ratio=0.85)
        cond_img.save(input_preview_path)
        with torch.no_grad():
            scene_codes = model([cond_img], device=device_str)
        # Save in float16 (~1 MB per product!)
        torch.save(scene_codes.detach().half().cpu(), scene_codes_path)
        front_az = _estimate_front_azimuth(model, scene_codes[0], category=category)
        meta = {
            "source_image": str(image_path),
            "category": category,
            "front_azimuth_deg": front_az,
            "schema_version": 2,
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        scene_codes = torch.load(scene_codes_path, map_location=device).float()
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        # Re-estimate front azimuth if schema upgraded
        if meta.get("schema_version") != 2:
            meta["front_azimuth_deg"] = _estimate_front_azimuth(model, scene_codes[0], category=category)
            meta["schema_version"] = 2
            meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    scene_code = scene_codes[0].to(device)
    front_az = float(meta["front_azimuth_deg"])

    rendered = []
    for req in views:
        # Either exact camera azimuth OR desired room-relative yaw (0=facing camera, +90=right, -90=left, 180=away)
        if "azimuth_deg" in req and req["azimuth_deg"] is not None:
            cam_az = float(req["azimuth_deg"]) % 360.0
        else:
            yaw_deg = float(req.get("yaw_deg") or 0.0)
            cam_az = (front_az - yaw_deg) % 360.0
        elev_deg = float(req.get("elevation_deg", 10.0))
        out_path = Path(req["output_path"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        rgba = _render_rgba_view(
            model=model,
            scene_code=scene_code,
            azimuth_deg=cam_az,
            elevation_deg=elev_deg,
            size=int(req.get("size") or size),
            camera_distance=float(req.get("camera_distance") or 1.9),
            fovy_deg=float(req.get("fovy_deg") or 38.0),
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
