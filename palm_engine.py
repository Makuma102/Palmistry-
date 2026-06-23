"""
palm_engine.py
Inference-side port of palmistry_strict_auto_onefile.py.

Keeps: image quality diagnostics, automatic palm crop, classical-CV pseudo-mask
(used as a confidence cross-check + fallback), best.pt model inference,
per-line feature extraction, strict acceptance gate, and the Vietnamese reading.

Drops: dataset building, training, downloading reference images — none of that
is needed to run a single prediction in the app.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch

from model import LINE_CLASSES, load_model

# -----------------------------
# Constants
# -----------------------------
CLASS_MAP = {
    0: "background",
    1: "palm_area",
    2: "life_line",
    3: "head_line",
    4: "heart_line",
    5: "minor_or_unknown_line",
}

FAILURE_MESSAGES = {
    "NO_HAND_FOUND": (
        "Ảnh chưa thấy bàn tay rõ.",
        "Hãy chụp một bàn tay mở, lòng bàn tay hướng thẳng vào camera, nền đơn giản và đủ sáng.",
    ),
    "PALM_TOO_SMALL": (
        "Lòng bàn tay chiếm quá ít khung hình.",
        "Hãy đưa tay gần camera hơn để lòng bàn tay chiếm khoảng 60–80% ảnh.",
    ),
    "BLURRY_IMAGE": (
        "Ảnh bị mờ/rung nên các đường nhỏ trên lòng bàn tay bị mất chi tiết.",
        "Hãy giữ tay/camera cố định, đặt tay cách camera khoảng 25–40 cm rồi chụp lại.",
    ),
    "TOO_DARK": (
        "Ảnh quá tối nên các đường trong lòng bàn tay không đủ rõ để nhận diện.",
        "Hãy chụp lại ở nơi có ánh sáng đều hơn, tránh để bóng che lòng bàn tay.",
    ),
    "TOO_BRIGHT": (
        "Ảnh quá sáng hoặc bị cháy vùng lòng bàn tay.",
        "Hãy tránh ánh sáng chiếu thẳng hoặc đèn quá gần; chụp ở ánh sáng đều hơn.",
    ),
    "GLARE_REFLECTION": (
        "Ảnh bị lóa trên lòng bàn tay.",
        "Hãy đổi góc chụp hoặc giảm ánh sáng trực tiếp để da không bị phản chiếu sáng mạnh.",
    ),
    "LOW_RESOLUTION": (
        "Ảnh có độ phân giải thấp, không đủ chi tiết để tách đường chỉ tay.",
        "Hãy dùng camera có độ phân giải cao hơn hoặc đưa tay gần hơn.",
    ),
    "LOW_LINE_CONTRAST": (
        "Lòng bàn tay thấy được nhưng đường chỉ tay có độ tương phản thấp.",
        "Hãy chụp gần hơn một chút, dùng ánh sáng đều hoặc hơi nghiêng từ bên hông để các đường nổi rõ hơn.",
    ),
    "NO_CONFIDENT_LINES": (
        "Hệ thống chưa nhận diện được đường chính nào đủ chắc từ ảnh này.",
        "Hãy chụp lại lòng bàn tay rõ hơn, đủ sáng, không mờ, không bị cắt mất cổ tay hoặc gốc ngón.",
    ),
    "OK": ("Ảnh đạt điều kiện phân tích.", ""),
}


@dataclass
class DiagnosticResult:
    status: str
    main_reason: str
    reason_vi: str
    fix_vi: str
    scores: Dict[str, float]
    measurements: Dict[str, float]


# -----------------------------
# Basic helpers
# -----------------------------
def normalize_score(x: float, lo: float, hi: float) -> float:
    if hi <= lo:
        return 0.0
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def percentile_clip_uint8(arr: np.ndarray, p_low: float = 1, p_high: float = 99) -> np.ndarray:
    lo, hi = np.percentile(arr, [p_low, p_high])
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.uint8)
    out = (arr.astype(np.float32) - lo) * 255.0 / (hi - lo)
    return np.clip(out, 0, 255).astype(np.uint8)


def resize_keep_aspect_pad(img: np.ndarray, out_size: int, pad_value: int = 0) -> Tuple[np.ndarray, Dict[str, Any]]:
    h, w = img.shape[:2]
    scale = out_size / max(h, w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    if img.ndim == 3:
        canvas = np.full((out_size, out_size, img.shape[2]), pad_value, dtype=img.dtype)
    else:
        canvas = np.full((out_size, out_size), pad_value, dtype=img.dtype)
    y0 = (out_size - nh) // 2
    x0 = (out_size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    meta = {"scale": scale, "x0": x0, "y0": y0, "new_w": nw, "new_h": nh, "orig_w": w, "orig_h": h}
    return canvas, meta


# -----------------------------
# Image quality / hand detection
# -----------------------------
def basic_image_metrics(img_rgb: np.ndarray) -> Dict[str, float]:
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    mean_brightness = float(np.mean(gray))
    std_contrast = float(np.std(gray))
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    saturated_hi = float(np.mean(gray > 245))
    edge = cv2.Canny(gray, 60, 160)
    edge_density = float(np.mean(edge > 0))
    return {
        "width": float(w), "height": float(h), "short_side": float(min(h, w)),
        "mean_brightness": mean_brightness,
        "std_contrast": std_contrast,
        "laplacian_variance": lap_var,
        "saturated_hi_ratio": saturated_hi,
        "edge_density": edge_density,
    }


def detect_skin_largest_contour(img_rgb: np.ndarray):
    h, w = img_rgb.shape[:2]
    ycrcb = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb)
    lower = np.array([0, 133, 77], dtype=np.uint8)
    upper = np.array([255, 180, 135], dtype=np.uint8)
    mask1 = cv2.inRange(ycrcb, lower, upper)
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    mask2 = cv2.inRange(hsv, np.array([0, 15, 40]), np.array([35, 255, 255]))
    mask = cv2.bitwise_or(mask1, mask2)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return mask, None, 0.0
    cnt = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    if area < 0.02 * h * w:
        return mask, None, normalize_score(area / (h * w), 0.0, 0.1)
    x, y, bw, bh = cv2.boundingRect(cnt)
    area_ratio = area / float(h * w)
    bbox_ratio = (bw * bh) / float(h * w)
    score = 0.0
    score += 0.45 * normalize_score(area_ratio, 0.05, 0.45)
    score += 0.25 * normalize_score(bbox_ratio, 0.12, 0.75)
    score += 0.15 * (1.0 - min(abs((bw / max(bh, 1)) - 0.75), 0.75) / 0.75)
    score += 0.15 * (1.0 if x > 0 and y > 0 and x + bw < w and y + bh < h else 0.5)
    return mask, (x, y, bw, bh), float(np.clip(score, 0, 1))


def crop_palm_auto(img_rgb: np.ndarray, out_size: int = 1024):
    h, w = img_rgb.shape[:2]
    skin_mask, bbox, hand_score = detect_skin_largest_contour(img_rgb)
    method = "skin_bbox"
    cropped_from = [0, 0, w, h]
    if bbox is not None:
        x, y, bw, bh = bbox
        pad_x = int(0.12 * bw)
        pad_y = int(0.12 * bh)
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(w, x + bw + pad_x)
        y1 = min(h, y + bh + pad_y)
        crop = img_rgb[y0:y1, x0:x1]
        crop_mask = skin_mask[y0:y1, x0:x1]
        cropped_from = [int(x0), int(y0), int(x1), int(y1)]
    else:
        method = "center_square_fallback"
        side = min(h, w)
        y0 = (h - side) // 2
        x0 = (w - side) // 2
        crop = img_rgb[y0:y0 + side, x0:x0 + side]
        crop_mask = np.ones((side, side), dtype=np.uint8) * 255
        cropped_from = [int(x0), int(y0), int(x0 + side), int(y0 + side)]
        hand_score = 0.35
    crop_sq, meta = resize_keep_aspect_pad(crop, out_size, pad_value=0)
    mask_sq, _ = resize_keep_aspect_pad(crop_mask, out_size, pad_value=0)
    mask_sq = (mask_sq > 0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    mask_sq = cv2.morphologyEx(mask_sq, cv2.MORPH_CLOSE, kernel, iterations=2)
    meta.update({"crop_method": method, "hand_score": float(hand_score), "crop_xyxy": cropped_from})
    return crop_sq, mask_sq, meta


def analyze_quality(img_rgb: np.ndarray, min_short_side: int = 480) -> DiagnosticResult:
    m = basic_image_metrics(img_rgb)
    _, bbox, hand_score = detect_skin_largest_contour(img_rgb)
    brightness = m["mean_brightness"]
    contrast = m["std_contrast"]
    lap = m["laplacian_variance"]
    short_side = m["short_side"]
    sat_hi = m["saturated_hi_ratio"]
    edge_density = m["edge_density"]

    brightness_score = 1.0 - min(abs(brightness - 135.0) / 110.0, 1.0)
    blur_score = normalize_score(lap, 45.0, 260.0)
    contrast_score = normalize_score(contrast, 20.0, 65.0)
    resolution_score = normalize_score(short_side, min_short_side * 0.65, min_short_side)
    glare_score = 1.0 - normalize_score(sat_hi, 0.03, 0.25)
    edge_score = normalize_score(edge_density, 0.015, 0.12)
    palm_detection_score = float(hand_score)
    image_quality_score = float(np.clip(
        0.20 * brightness_score + 0.25 * blur_score + 0.20 * contrast_score +
        0.15 * resolution_score + 0.10 * glare_score + 0.10 * palm_detection_score,
        0, 1
    ))
    line_visibility_score = float(np.clip(0.45 * contrast_score + 0.35 * edge_score + 0.20 * blur_score, 0, 1))

    scores = {
        "image_quality_score": image_quality_score,
        "brightness_score": float(np.clip(brightness_score, 0, 1)),
        "blur_score": float(np.clip(blur_score, 0, 1)),
        "contrast_score": float(np.clip(contrast_score, 0, 1)),
        "resolution_score": float(np.clip(resolution_score, 0, 1)),
        "glare_score": float(np.clip(glare_score, 0, 1)),
        "palm_detection_score": palm_detection_score,
        "line_visibility_score": line_visibility_score,
    }
    reason = "OK"
    if palm_detection_score < 0.25:
        reason = "NO_HAND_FOUND"
    elif short_side < min_short_side * 0.65:
        reason = "LOW_RESOLUTION"
    elif blur_score < 0.35:
        reason = "BLURRY_IMAGE"
    elif brightness < 65:
        reason = "TOO_DARK"
    elif brightness > 215 or sat_hi > 0.22:
        reason = "TOO_BRIGHT"
    elif contrast_score < 0.35 or line_visibility_score < 0.35:
        reason = "LOW_LINE_CONTRAST"
    elif image_quality_score < 0.55:
        weakest = min(scores.items(), key=lambda kv: kv[1])[0]
        reason = {
            "brightness_score": "TOO_DARK" if brightness < 135 else "TOO_BRIGHT",
            "blur_score": "BLURRY_IMAGE",
            "contrast_score": "LOW_LINE_CONTRAST",
            "resolution_score": "LOW_RESOLUTION",
            "glare_score": "GLARE_REFLECTION",
            "palm_detection_score": "NO_HAND_FOUND",
            "line_visibility_score": "LOW_LINE_CONTRAST",
        }.get(weakest, "LOW_LINE_CONTRAST")

    status = "ok" if reason == "OK" else "need_retake"
    reason_vi, fix_vi = FAILURE_MESSAGES[reason]
    return DiagnosticResult(status, reason, reason_vi, fix_vi, scores, m)


# -----------------------------
# Classical CV pseudo-mask (confidence cross-check + fallback)
# -----------------------------
def clahe_gray(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def gabor_max_response(gray: np.ndarray, ksize: int = 17) -> np.ndarray:
    responses = []
    for theta in np.linspace(0, np.pi, 12, endpoint=False):
        kernel = cv2.getGaborKernel((ksize, ksize), sigma=4.0, theta=theta, lambd=8.0, gamma=0.45, psi=0)
        kernel -= kernel.mean()
        resp = cv2.filter2D(gray, cv2.CV_32F, kernel)
        responses.append(np.abs(resp))
    mx = np.max(np.stack(responses, axis=0), axis=0)
    return percentile_clip_uint8(mx, 2, 99)


def directional_blackhat(gray: np.ndarray) -> np.ndarray:
    outs = []
    for length in (15, 23, 31):
        for angle in (0, 30, 60, 90, 120, 150):
            kernel = np.zeros((length, length), dtype=np.uint8)
            center = length // 2
            rad = math.radians(angle)
            dx = int(math.cos(rad) * center)
            dy = int(math.sin(rad) * center)
            p1 = (center - dx, center - dy)
            p2 = (center + dx, center + dy)
            cv2.line(kernel, p1, p2, 1, 1)
            bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
            outs.append(bh)
    out = np.max(np.stack(outs, axis=0), axis=0)
    return percentile_clip_uint8(out, 1, 99)


def remove_small_components(mask: np.ndarray, min_area: int = 20) -> np.ndarray:
    mask = (mask > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = np.zeros_like(mask)
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            out[labels == i] = 1
    return out.astype(np.uint8) * 255


def zhang_suen_thinning(binary: np.ndarray, max_iter: int = 100) -> np.ndarray:
    img = (binary > 0).astype(np.uint8)
    prev = np.zeros_like(img)
    count = 0
    while not np.array_equal(img, prev) and count < max_iter:
        prev = img.copy()
        for step in (0, 1):
            to_remove = []
            ys, xs = np.where(img[1:-1, 1:-1] > 0)
            ys = ys + 1
            xs = xs + 1
            for y, x in zip(ys, xs):
                p2 = img[y - 1, x]; p3 = img[y - 1, x + 1]; p4 = img[y, x + 1]
                p5 = img[y + 1, x + 1]; p6 = img[y + 1, x]; p7 = img[y + 1, x - 1]
                p8 = img[y, x - 1]; p9 = img[y - 1, x - 1]
                ps = [p2, p3, p4, p5, p6, p7, p8, p9]
                B = sum(ps)
                if B < 2 or B > 6:
                    continue
                A = 0
                seq = ps + [p2]
                for k in range(8):
                    if seq[k] == 0 and seq[k + 1] == 1:
                        A += 1
                if A != 1:
                    continue
                if step == 0:
                    if p2 * p4 * p6 != 0:
                        continue
                    if p4 * p6 * p8 != 0:
                        continue
                else:
                    if p2 * p4 * p8 != 0:
                        continue
                    if p2 * p6 * p8 != 0:
                        continue
                to_remove.append((y, x))
            for y, x in to_remove:
                img[y, x] = 0
        count += 1
    return (img * 255).astype(np.uint8)


def skeletonize_mask(binary: np.ndarray) -> np.ndarray:
    binary = (binary > 0).astype(np.uint8) * 255
    try:
        if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
            return cv2.ximgproc.thinning(binary)
    except Exception:
        pass
    try:
        from skimage.morphology import skeletonize
        sk = skeletonize(binary > 0)
        return sk.astype(np.uint8) * 255
    except Exception:
        h, w = binary.shape
        if max(h, w) > 768:
            small = cv2.resize(binary, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
            sk = zhang_suen_thinning(small, max_iter=80)
            return cv2.resize(sk, (w, h), interpolation=cv2.INTER_NEAREST)
        return zhang_suen_thinning(binary, max_iter=100)


def estimate_thumb_side(palm_mask: np.ndarray) -> str:
    m = (palm_mask > 0).astype(np.uint8)
    h, w = m.shape
    zone = m[int(0.30 * h):int(0.85 * h), :]
    left = float(np.sum(zone[:, :w // 2]))
    right = float(np.sum(zone[:, w // 2:]))
    if right > left * 1.08:
        return "right"
    return "left"


def component_features(comp_mask: np.ndarray) -> Dict[str, float]:
    ys, xs = np.where(comp_mask > 0)
    if len(xs) == 0:
        return {}
    h, w = comp_mask.shape
    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    length = len(xs)
    cx, cy = float(np.mean(xs) / w), float(np.mean(ys) / h)
    pts = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
    if len(pts) > 2:
        pts -= pts.mean(axis=0, keepdims=True)
        cov = np.cov(pts.T)
        vals, vecs = np.linalg.eigh(cov)
        v = vecs[:, np.argmax(vals)]
        angle = float(abs(math.atan2(v[1], v[0])))
        if angle > math.pi / 2:
            angle = math.pi - angle
    else:
        angle = 0.0
    return {
        "x0": x0 / w, "x1": x1 / w, "y0": y0 / h, "y1": y1 / h,
        "bw": bw / w, "bh": bh / h, "length_px": float(length),
        "cx": cx, "cy": cy, "angle": angle,
        "horizontalness": float(1.0 - min(abs(angle - 0.0) / (math.pi / 2), 1.0)),
        "verticalness": float(1.0 - min(abs(angle - math.pi / 2) / (math.pi / 2), 1.0)),
        "diagonalness": float(1.0 - min(abs(angle - math.pi / 4) / (math.pi / 4), 1.0)),
    }


def score_component_as_line(feat: Dict[str, float], thumb_side: str) -> Dict[str, float]:
    if not feat:
        return {"life_line": 0.0, "head_line": 0.0, "heart_line": 0.0, "minor": 0.0}
    cx, cy = feat["cx"], feat["cy"]
    bw = feat["bw"]
    length_norm = normalize_score(feat["length_px"], 30, 600)
    horiz = feat["horizontalness"]
    diag = feat["diagonalness"]
    vert = feat["verticalness"]
    heart_zone = 1.0 - min(abs(cy - 0.30) / 0.22, 1.0)
    heart_score = 0.36 * heart_zone + 0.24 * horiz + 0.16 * normalize_score(bw, 0.16, 0.55) + 0.24 * length_norm
    head_zone = 1.0 - min(abs(cy - 0.50) / 0.24, 1.0)
    head_score = 0.34 * head_zone + 0.18 * horiz + 0.16 * diag + 0.14 * normalize_score(bw, 0.14, 0.60) + 0.18 * length_norm
    if thumb_side == "left":
        side_score = 1.0 - min(abs(cx - 0.28) / 0.32, 1.0)
    else:
        side_score = 1.0 - min(abs(cx - 0.72) / 0.32, 1.0)
    lower_span = normalize_score(feat["y1"] - feat["y0"], 0.12, 0.50)
    life_score = 0.30 * side_score + 0.22 * lower_span + 0.14 * diag + 0.10 * vert + 0.24 * length_norm
    return {
        "life_line": float(np.clip(life_score, 0, 1)),
        "head_line": float(np.clip(head_score, 0, 1)),
        "heart_line": float(np.clip(heart_score, 0, 1)),
        "minor": float(np.clip(0.45 * length_norm + 0.20 * max(horiz, diag, vert), 0, 1)),
    }


def create_strict_pseudo_mask(img_rgb: np.ndarray, out_size: int = 1024, strict_line_threshold: float = 0.72):
    crop, palm_mask, crop_meta = crop_palm_auto(img_rgb, out_size=out_size)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (3, 3), 0)
    clahe = clahe_gray(gray_blur)
    blackhat = directional_blackhat(clahe)
    gabor = gabor_max_response(clahe)
    edges = cv2.Canny(clahe, 40, 130)
    combined = cv2.addWeighted(blackhat, 0.52, gabor, 0.33, 0)
    combined = cv2.addWeighted(combined, 0.85, edges, 0.15, 0)
    pm = (palm_mask > 0).astype(np.uint8) * 255
    pm_erode = cv2.erode(pm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)), iterations=1)
    combined = cv2.bitwise_and(combined, pm_erode)
    palm_vals = combined[pm_erode > 0]
    if palm_vals.size == 0:
        line_binary = np.zeros_like(gray)
    else:
        thr = max(18, int(np.percentile(palm_vals, 88)))
        _, line_binary = cv2.threshold(combined, thr, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    line_binary = cv2.morphologyEx(line_binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    line_binary = remove_small_components(line_binary, min_area=max(12, int(out_size * out_size * 0.000015)))
    skeleton = skeletonize_mask(line_binary)
    skeleton = remove_small_components(skeleton, min_area=max(8, int(out_size * out_size * 0.000006)))
    thumb_side = estimate_thumb_side(pm)

    sem = np.zeros((out_size, out_size), dtype=np.uint8)
    sem[pm > 0] = 1
    sk_bin = (skeleton > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(sk_bin, 8)
    comps = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < max(10, out_size * 0.012):
            continue
        comp = (labels == i).astype(np.uint8)
        feat = component_features(comp)
        if not feat:
            continue
        scores = score_component_as_line(feat, thumb_side)
        comps.append({"idx": i, "area": int(area), "feat": feat, "scores": scores, "mask": comp})

    assigned = set()
    line_scores = {"life_line": 0.0, "head_line": 0.0, "heart_line": 0.0}
    line_lengths = {"life_line": 0.0, "head_line": 0.0, "heart_line": 0.0}
    label_to_class = {"life_line": 2, "head_line": 3, "heart_line": 4}
    for line_name in ["life_line", "head_line", "heart_line"]:
        best = None
        best_score = 0.0
        for c in comps:
            if c["idx"] in assigned:
                continue
            s = c["scores"][line_name]
            if s > best_score:
                best_score = s
                best = c
        if best is not None and best_score >= strict_line_threshold:
            sem[best["mask"] > 0] = label_to_class[line_name]
            assigned.add(best["idx"])
            line_scores[line_name] = float(best_score)
            line_lengths[line_name] = float(best["feat"]["length_px"])

    minor_pixels = 0
    for c in comps:
        if c["idx"] in assigned:
            continue
        if c["scores"]["minor"] >= 0.25:
            sem[c["mask"] > 0] = 5
            minor_pixels += int(np.sum(c["mask"] > 0))

    sem2 = sem.copy()
    for cls in (2, 3, 4, 5):
        cm = (sem == cls).astype(np.uint8) * 255
        if np.sum(cm) > 0:
            cm = cv2.dilate(cm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1)
            sem2[cm > 0] = cls
    sem = sem2
    line_pixel_ratio = float(np.mean(np.isin(sem, [2, 3, 4, 5])))
    main_count = int(sum(1 for v in line_scores.values() if v >= strict_line_threshold))
    mask_quality_score = float(np.clip(
        0.25 * normalize_score(line_pixel_ratio, 0.002, 0.035) +
        0.25 * (main_count / 3.0) +
        0.25 * np.mean(list(line_scores.values())) +
        0.25 * crop_meta.get("hand_score", 0.0),
        0, 1
    ))
    report = {
        "crop_meta": crop_meta,
        "thumb_side_estimate": thumb_side,
        "line_scores": line_scores,
        "line_lengths": line_lengths,
        "main_line_count": main_count,
        "minor_pixels": minor_pixels,
        "line_pixel_ratio": line_pixel_ratio,
        "mask_quality_score": mask_quality_score,
        "component_count": len(comps),
        "strict_line_threshold": strict_line_threshold,
    }
    return crop, sem, report


def make_overlay(img_rgb: np.ndarray, sem: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    colors = {
        0: (0, 0, 0),
        1: (50, 180, 50),
        2: (255, 60, 60),     # life - red
        3: (70, 130, 255),    # head - blue
        4: (230, 90, 230),    # heart - magenta
        5: (255, 200, 0),     # minor - amber
    }
    overlay = img_rgb.copy()
    color_img = np.zeros_like(img_rgb)
    for cls, col in colors.items():
        color_img[sem == cls] = col
    mask = sem > 0
    overlay[mask] = (img_rgb[mask] * (1 - alpha) + color_img[mask] * alpha).astype(np.uint8)
    return overlay


def line_feature_from_mask(sem: np.ndarray, cls: int) -> Dict[str, Any]:
    m = (sem == cls).astype(np.uint8) * 255
    if np.sum(m) == 0:
        return {"detected": False}
    sk = skeletonize_mask(m)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((sk > 0).astype(np.uint8), 8)
    comps = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= 5:
            comp = (labels == i).astype(np.uint8)
            feat = component_features(comp)
            if feat:
                comps.append(feat)
    if not comps:
        return {"detected": False}
    length = sum(f["length_px"] for f in comps)
    largest = max(comps, key=lambda f: f["length_px"])
    h, w = sem.shape
    density = float(np.mean(m > 0))
    sk_bin = (sk > 0).astype(np.uint8)
    kernel = np.ones((3, 3), dtype=np.uint8)
    neigh = cv2.filter2D(sk_bin, -1, kernel)
    endpoints = int(np.sum((sk_bin == 1) & (neigh == 2)))
    intersections = int(np.sum((sk_bin == 1) & (neigh >= 4)))
    return {
        "detected": True,
        "length_px": float(length),
        "length_norm": float(length / max(h, w)),
        "density": density,
        "component_count": len(comps),
        "largest_component_length_px": float(largest["length_px"]),
        "cx": largest["cx"], "cy": largest["cy"],
        "angle": largest["angle"],
        "horizontalness": largest["horizontalness"],
        "verticalness": largest["verticalness"],
        "diagonalness": largest["diagonalness"],
        "endpoint_proxy_count": endpoints,
        "intersection_proxy_count": intersections,
    }


def describe_length(x: float) -> str:
    if x >= 0.55:
        return "dài"
    if x >= 0.30:
        return "vừa"
    return "ngắn"


def vietnamese_reading(accepted: Dict[str, Dict[str, Any]]) -> str:
    parts = ["KẾT QUẢ PHÂN TÍCH CHỈ TAY", ""]
    if "life_line" in accepted:
        f = accepted["life_line"]
        cont = "tương đối liền mạch" if f.get("component_count", 1) <= 2 else "có vài đoạn tách nhỏ"
        parts += [
            "Sinh đạo:",
            f"Sinh đạo được nhận diện rõ, độ dài tương đối {describe_length(f.get('length_norm', 0))} và {cont}. "
            f"Dạng này nghiêng về nền tảng sức bền ổn, khả năng hồi phục tốt và có xu hướng bám lâu với mục tiêu "
            f"khi đã chọn đúng môi trường.",
            "",
        ]
    if "head_line" in accepted:
        f = accepted["head_line"]
        direction = "thiên ngang/thực tế" if f.get("horizontalness", 0) >= f.get("diagonalness", 0) else "hơi xuôi chéo, thiên về trực giác/sáng tạo"
        parts += [
            "Trí đạo:",
            f"Trí đạo được nhận diện rõ và {direction}. Điều này nghiêng về kiểu tư duy có khả năng phân tích, "
            f"học sâu và tự xây hệ thống suy nghĩ riêng; nếu đường hơi xuôi chéo, yếu tố sáng tạo và trực giác sẽ "
            f"nổi bật hơn.",
            "",
        ]
    if "heart_line" in accepted:
        f = accepted["heart_line"]
        parts += [
            "Tâm đạo:",
            f"Tâm đạo được nhận diện rõ ở vùng trên lòng bàn tay, độ dài tương đối {describe_length(f.get('length_norm', 0))}. "
            f"Hệ đọc nghiêng về kiểu cảm xúc rõ, biết quan tâm và cần sự ổn định trong các mối quan hệ thân thiết.",
            "",
        ]
    traits = []
    if "head_line" in accepted:
        traits.append("tư duy sâu")
    if "heart_line" in accepted:
        traits.append("cảm xúc rõ")
    if "life_line" in accepted:
        traits.append("khả năng bền bỉ")
    if not traits:
        traits = ["một số đặc điểm đủ điều kiện phân tích"]
    parts += [
        "Tổng hợp:",
        "Các đường đủ điều kiện phân tích cho thấy người này nghiêng về nhóm có " + ", ".join(traits) +
        ". Khi có mục tiêu rõ và môi trường phù hợp, người này có khả năng phát triển ổn định hơn.",
    ]
    return "\n".join(parts)


# -----------------------------
# Main entry point used by the Streamlit app
# -----------------------------
class PalmReader:
    """Loads best.pt once, then exposes .analyze(frame_rgb) for repeated use."""

    def __init__(self, checkpoint_path: str, device: Optional[str] = None,
                 out_size: int = 1024, min_short_side: int = 480,
                 strict_line_threshold: float = 0.72, read_threshold: float = 0.55,
                 min_image_quality: float = 0.45):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.input_size, self.val_scores, self.class_map = load_model(checkpoint_path, self.device)
        self.out_size = out_size
        self.min_short_side = min_short_side
        self.strict_line_threshold = strict_line_threshold
        self.read_threshold = read_threshold
        self.min_image_quality = min_image_quality

    def analyze(self, img_rgb: np.ndarray) -> Dict[str, Any]:
        diag = analyze_quality(img_rgb, min_short_side=self.min_short_side)

        # Hard gate: only block before the model runs for genuinely unusable input
        # (no hand in frame, or resolution too low to resize sanely). Lighting/
        # contrast heuristics are too coarse to veto a result the model is
        # actually confident about, so they no longer block here — they only
        # get used later as the *explanation* if the model itself finds nothing.
        if diag.main_reason in ("NO_HAND_FOUND", "LOW_RESOLUTION"):
            out = asdict(diag)
            out["status"] = "need_retake"
            return out

        crop, pseudo_sem, pseudo_report = create_strict_pseudo_mask(
            img_rgb, out_size=self.out_size, strict_line_threshold=self.strict_line_threshold
        )

        inp = cv2.resize(crop, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        x = torch.from_numpy(inp.transpose(2, 0, 1)).float() / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        x = ((x - mean) / std).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(x)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
            pred = np.argmax(probs, axis=0).astype(np.uint8)
            pred = cv2.resize(pred, (self.out_size, self.out_size), interpolation=cv2.INTER_NEAREST)

        sem = pred
        model_scores: Dict[str, float] = {}
        for cls, name in LINE_CLASSES.items():
            cls_mask = pred == cls
            if np.any(cls_mask):
                pmap = cv2.resize(probs[cls], (self.out_size, self.out_size), interpolation=cv2.INTER_LINEAR)
                model_scores[name] = float(np.mean(pmap[cls_mask]))
            else:
                model_scores[name] = 0.0

        accepted: Dict[str, Dict[str, Any]] = {}
        rejected: Dict[str, Any] = {}
        for cls, name in LINE_CLASSES.items():
            feat = line_feature_from_mask(sem, cls)
            pseudo_s = float(pseudo_report.get("line_scores", {}).get(name, 0.0))
            pred_s = float(model_scores.get(name, 0.0))
            val_s = float(self.val_scores.get(f"dice_{name}", 1.0))
            length_s = normalize_score(feat.get("length_norm", 0.0), 0.08, 0.45) if feat.get("detected") else 0.0

            # The model's own pixel-confidence is now the primary signal.
            # template_s (classical-CV cross-check) and length_s only ever help —
            # they're blended in as soft bonuses, not hard multiplicative vetoes,
            # so a confident model prediction can no longer get rejected by a
            # noisy whole-image heuristic.
            support = 0.6 * pred_s + 0.25 * length_s + 0.15 * pseudo_s
            final = float(np.clip(support * (0.5 + 0.5 * val_s), 0, 1))

            item = {"final_score": final, "model_score": pred_s, "template_score": pseudo_s,
                     "validation_score": val_s, **feat}
            if feat.get("detected") and pred_s >= self.read_threshold:
                accepted[name] = item
            else:
                rejected[name] = item

        overlay = make_overlay(crop, sem)

        if not accepted:
            # Nothing the model trusts was found — now the lighting/contrast
            # heuristics earn their keep as the most useful explanation for why.
            reason = diag.main_reason if diag.main_reason != "OK" else "NO_CONFIDENT_LINES"
            if diag.main_reason == "OK" and diag.scores.get("line_visibility_score", 0) < 0.40:
                reason = "LOW_LINE_CONTRAST"
            reason_vi, fix_vi = FAILURE_MESSAGES.get(reason, FAILURE_MESSAGES["NO_CONFIDENT_LINES"])
            return {
                "status": "need_retake",
                "main_reason": reason,
                "reason_vi": reason_vi,
                "fix_vi": fix_vi,
                "scores": diag.scores,
                "line_scores": rejected,
                "crop": crop,
                "overlay": overlay,
                "mask": sem,
            }

        reading = vietnamese_reading(accepted)
        return {
            "status": "success",
            "accepted_lines": accepted,
            "rejected_lines": rejected,
            "scores": diag.scores,
            "reading_vi": reading,
            "crop": crop,
            "overlay": overlay,
            "mask": sem,
        }
