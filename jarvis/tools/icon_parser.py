"""Lightweight <30ms NumPy + Pillow UI icon detector (zero PyTorch/YOLO/VLM RAM overhead)."""
from __future__ import annotations

from collections import deque


def is_available() -> bool:
    """Always True: uses only Pillow and NumPy already in the core environment."""
    return True


def _find_color_buttons(
    rgb,
    mask,
    screen_w: int,
    screen_h: int,
    iw: int,
    ih: int,
    label: str,
    min_w: float,
    max_w: float,
    min_h: float,
    max_h: float,
    min_ratio: float,
    max_ratio: float,
) -> list[tuple[int, dict]]:
    """Find compact button-sized connected regions in a boolean mask with interior icon contrast."""
    import numpy as np

    ys, xs = np.nonzero(mask)
    if len(xs) < 12:
        return []

    h_m, w_m = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    sx = screen_w / float(iw)
    sy = screen_h / float(ih)
    found: list[tuple[int, dict]] = []

    for sy0, sx0 in zip(ys.tolist(), xs.tolist()):
        if visited[sy0, sx0]:
            continue
        q = deque([(sy0, sx0)])
        visited[sy0, sx0] = True
        min_x = max_x = sx0
        min_y = max_y = sy0
        count = 0

        while q:
            cy, cx = q.popleft()
            count += 1
            if cx < min_x:
                min_x = cx
            if cx > max_x:
                max_x = cx
            if cy < min_y:
                min_y = cy
            if cy > max_y:
                max_y = cy
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < h_m and 0 <= nx < w_m and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    q.append((ny, nx))

        if count < 6:
            continue

        bw_px = max_x - min_x + 1
        bh_px = max_y - min_y + 1
        bw_pt = bw_px * sx
        bh_pt = bh_px * sy
        if not (min_w <= bw_pt <= max_w and min_h <= bh_pt <= max_h):
            continue
        aspect = bw_pt / max(bh_pt, 1e-3)
        if not (min_ratio <= aspect <= max_ratio):
            continue

        fill_ratio = count / float(bw_px * bh_px)
        if fill_ratio < 0.35:
            continue

        # Check center patch for dark/white play-triangle contrast inside the colored button
        cx_px = (min_x + max_x) // 2
        cy_px = (min_y + max_y) // 2
        rx = max(2, bw_px // 4)
        ry = max(2, bh_px // 4)
        center_mask = mask[max(0, cy_px - ry) : min(h_m, cy_px + ry + 1), max(0, cx_px - rx) : min(w_m, cx_px + rx + 1)]
        center_rgb = rgb[max(0, cy_px - ry) : min(h_m, cy_px + ry + 1), max(0, cx_px - rx) : min(w_m, cx_px + rx + 1)]
        non_btn = ~center_mask
        if not np.any(non_btn):
            continue
        luma = (0.299 * center_rgb[:, :, 0] + 0.587 * center_rgb[:, :, 1] + 0.114 * center_rgb[:, :, 2])[non_btn]
        if not (np.any(luma < 95) or np.any(luma > 195)):
            continue

        pt_x = max(0, min(screen_w, round(((min_x + max_x) / 2.0) * sx)))
        pt_y = max(0, min(screen_h, round(((min_y + max_y) / 2.0) * sy)))
        max_dim = max(bw_pt, bh_pt)
        if max_dim <= 26:
            size_label = "Small play button"
        elif max_dim >= 34:
            size_label = "Large play button (playlist/header)"
        else:
            size_label = label
        found.append((count, {
            "role": "icon",
            "label": size_label,
            "x": pt_x,
            "y": pt_y,
            "w": round(bw_pt),
            "h": round(bh_pt),
        }))

    found.sort(key=lambda item: item[0], reverse=True)
    return found


def detect_icons(
    image_path: str,
    screen_w: int,
    screen_h: int,
    max_icons: int = 20,
    offset_x: int = 0,
    offset_y: int = 0,
    window_crop: bool = False,
) -> list[dict]:
    """Detect Play/action icons in <30ms using NumPy + Pillow across any monitor."""
    if not image_path:
        return []
    try:
        import numpy as np
        from PIL import Image

        img = Image.open(image_path).convert("RGB")
        orig_w, orig_h = img.size
        if orig_w <= 0 or orig_h <= 0:
            return []

        max_w = 1280
        if orig_w > max_w:
            iw = max_w
            ih = max(1, round(orig_h * (max_w / float(orig_w))))
            img = img.resize((iw, ih), getattr(getattr(Image, "Resampling", Image), "BILINEAR", Image.BILINEAR))
        else:
            iw, ih = orig_w, orig_h

        rgb = np.asarray(img, dtype=np.int16)
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

        # Skip window titlebar/menubar; skip bottom Dock only on full-display captures
        top_pt = 24.0 if window_crop else 32.0
        bot_pt = float(screen_h) if window_crop else float(max(0, screen_h - 90))
        top_px = max(0, int(round(top_pt * ih / max(screen_h, 1))))
        bot_px = min(ih, int(round(bot_pt * ih / max(screen_h, 1))))
        in_app = np.zeros((ih, iw), dtype=bool)
        if bot_px > top_px:
            in_app[top_px:bot_px, :] = True

        # Green circular Play button (Spotify, etc.)
        green_mask = in_app & (g >= 145) & ((g - r) >= 45) & ((g - b) >= 35)
        green_hits = _find_color_buttons(
            rgb, green_mask, screen_w, screen_h, iw, ih,
            label="Play button", min_w=12, max_w=95, min_h=12, max_h=95, min_ratio=0.7, max_ratio=1.4,
        )

        # Red/pink media Play button (YouTube / Apple Music)
        red_mask = in_app & (r >= 185) & ((r - g) >= 90) & ((r - b) >= 70)
        red_hits = _find_color_buttons(
            rgb, red_mask, screen_w, screen_h, iw, ih,
            label="Play button", min_w=12, max_w=110, min_h=12, max_h=85, min_ratio=0.7, max_ratio=2.2,
        )

        icons: list[dict] = []
        for _, item in green_hits + red_hits:
            gx = item["x"] + int(offset_x)
            gy = item["y"] + int(offset_y)
            if any(abs(ex["x"] - gx) <= 14 and abs(ex["y"] - gy) <= 14 for ex in icons):
                continue
            icons.append({
                "role": "icon",
                "label": item["label"],
                "x": gx,
                "y": gy,
                "w": item.get("w", 0),
                "h": item.get("h", 0),
            })
            if len(icons) >= max_icons:
                break
        return icons
    except Exception:
        return []
