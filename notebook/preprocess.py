import cv2
import numpy as np
from PIL import Image, ImageOps

_session = None

MIN_RES = 100
BLUR_MIN = 50.0
V_MIN, V_MAX = 40, 235
MEAT_MIN_RATIO = 0.08


def quality_info(img: Image.Image) -> dict:
    """Menghitung metrik kualitas gambar identik dengan validate_image() di app.py."""
    rgb = np.asarray(img.convert('RGB'))
    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    v_mean = float(hsv[..., 2].mean())
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    meat_ratio = float((((hue <= 25) | (hue >= 165)) & (sat >= 30) & (val >= 50)).mean())

    return {
        'width': int(w),
        'height': int(h),
        'aspect': float(w / max(h, 1)),
        'brightness': float(rgb.mean()),
        'v_mean': v_mean,
        'sharpness': sharpness,
        'meat_ratio': meat_ratio,
        'ok_res': bool(min(h, w) >= MIN_RES),
        'ok_sharp': bool(sharpness >= BLUR_MIN),
        'ok_light': bool(V_MIN <= v_mean <= V_MAX),
        'ok_meat': bool(meat_ratio >= MEAT_MIN_RATIO),
    }


def preprocess(img: Image.Image, size: int = 224, use_rembg: bool = False):
    """PIL image -> (PIL size x size siap masuk preprocess_input, dict info kualitas)."""
    global _session
    img = ImageOps.exif_transpose(img).convert('RGB')
    info = quality_info(img)

    if not use_rembg:
        # 100% identik dengan app.py (bilinear resize 224x224 tanpa rembg)
        out = img.resize((size, size), Image.BILINEAR)
        info['fg_ratio'] = 1.0
        return out, info

    from rembg import remove, new_session
    if _session is None:
        _session = new_session('u2net')
    img_small = img.copy()
    img_small.thumbnail((1280, 1280))
    arr = np.asarray(remove(img_small, session=_session).convert('RGBA'))
    alpha = arr[:, :, 3]
    ys, xs = np.where(alpha > 20)
    info['fg_ratio'] = float((alpha > 20).mean())
    if len(xs):
        x1, x2 = max(0, xs.min() - 10), min(arr.shape[1], xs.max() + 11)
        y1, y2 = max(0, ys.min() - 10), min(arr.shape[0], ys.max() + 11)
        arr = arr[y1:y2, x1:x2]
        info['aspect'] = float((x2 - x1) / max(y2 - y1, 1))
    a = arr[:, :, 3:].astype(np.float32) / 255.0
    comp = (arr[:, :, :3] * a + 128 * (1 - a)).astype(np.uint8)
    out = ImageOps.pad(Image.fromarray(comp), (size, size), color=(128, 128, 128))
    return out, info
