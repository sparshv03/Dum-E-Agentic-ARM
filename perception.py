"""
perception.py - color + shape detection for a top-down Viam camera.

Import from your own main script:

    from perception import scan_scene, detect_objects, annotate, grab_frame

    camera = Camera.from_robot(robot, "cam")
    scene = await scan_scene(camera)     # {"summary": "...", "objects": [...]}

Each object: id, color, shape, center_px, angle_deg, area_px, bbox.
The scene also has image_size_px: [width, height].
Assumes colored objects on a fairly neutral (white/gray/black) surface.
"""
import math
from collections import Counter

import cv2
import numpy as np

# ---------------------------------------------------------------- tuning knobs
SAT_MIN = 150        # min saturation to count as "an object" (0-255)
VAL_MIN = 60        # min brightness (rejects dark shadows)
MIN_AREA_PX = 700   # ignore blobs smaller than this
# OpenCV hue is 0-179. Bands are [lo, hi). Red wraps around 0, handled below.
HUE_BANDS = [
    ("orange", 8, 22),
    ("yellow", 22, 36),
    ("green", 36, 86),
    ("blue", 86, 131),
    ("purple", 131, 170),
]
# --------------------------------------------------------------------------


def classify_hue(h: float) -> str:
    for name, lo, hi in HUE_BANDS:
        if lo <= h < hi:
            return name
    return "red"  # h < 8 or h >= 170


def classify_shape(contour) -> tuple[str, float]:
    """Return (shape_name, angle_deg). Angle comes from the min-area rectangle."""
    area = cv2.contourArea(contour)
    peri = cv2.arcLength(contour, True)
    approx = cv2.approxPolyDP(contour, 0.04 * peri, True)
    n = len(approx)

    (_, _), (w, h), angle = cv2.minAreaRect(contour)
    aspect = max(w, h) / (min(w, h) + 1e-9)
    angle = angle % 90  # grasp-relevant rotation, 0-90 deg

    # How much of its enclosing circle does the blob fill? circle ~1.0, square ~0.64.
    _, radius = cv2.minEnclosingCircle(contour)
    fill = area / (math.pi * radius * radius + 1e-9)

    if fill > 0.90:
        shape = "circle"
    elif n == 3:
        shape = "triangle"
    elif n == 4:
        shape = "square" if aspect < 1.2 else "rectangle"
    # elif n == 5:
    #     shape = "pentagon"
    # elif n == 6:
    #     shape = "hexagon"
    else:
        shape = "other"
    return shape, float(angle)


def mean_hue(hsv: np.ndarray, mask: np.ndarray) -> float:
    """Circular mean of hue (so reds near 0 and 179 average correctly)."""
    hues = hsv[..., 0][mask > 0].astype(np.float32) * (2 * math.pi / 180.0)
    if hues.size == 0:
        return 0.0
    ang = math.atan2(np.sin(hues).mean(), np.cos(hues).mean())
    return (ang % (2 * math.pi)) * 180.0 / (2 * math.pi)


def detect_objects(frame_bgr: np.ndarray) -> list[dict]:
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame_bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    fg = ((hsv[..., 1] >= SAT_MIN) & (hsv[..., 2] >= VAL_MIN)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k)

    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    objects = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_AREA_PX:
            continue
        m = cv2.moments(c)
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]

        inner = np.zeros(fg.shape, np.uint8)
        cv2.drawContours(inner, [c], -1, 255, -1)
        inner = cv2.erode(inner, k, iterations=2)  # skip blurry edge pixels
        color = classify_hue(mean_hue(hsv, inner))
        shape, angle = classify_shape(c)
        x, y, w, h = cv2.boundingRect(c)
        objects.append(
            {
                "color": color,
                "shape": shape,
                "center_px": [round(cx, 1), round(cy, 1)],
                "angle_deg": round(angle, 1),
                "area_px": int(area),
                "bbox": [x, y, w, h],
            }
        )

    # stable ids: left-to-right, top-to-bottom
    objects.sort(key=lambda o: (round(o["center_px"][1] / 50), o["center_px"][0]))
    for i, o in enumerate(objects):
        o["id"] = i
    return objects


def annotate(frame_bgr: np.ndarray, objects: list[dict]) -> np.ndarray:
    out = frame_bgr.copy()
    for o in objects:
        x, y, w, h = o["bbox"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 0), 2)
        label = f'#{o["id"]} {o["color"]} {o["shape"]}'
        cv2.putText(out, label, (x, max(15, y - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 2, cv2.LINE_AA)
        cx, cy = map(int, o["center_px"])
        cv2.circle(out, (cx, cy), 4, (0, 0, 0), -1)
    return out


def summarize(objects: list[dict]) -> str:
    if not objects:
        return "no objects"
    counts = Counter(f'{o["color"]} {o["shape"]}' for o in objects)
    return ", ".join(f"{n}x {k}" for k, n in counts.items())


# ------------------------------------------------------------- Viam plumbing
async def grab_frame(camera) -> np.ndarray:
    """Pull one frame from a Viam camera as a BGR numpy array."""
    from viam.media.utils.pil import viam_to_pil_image

    images, _meta = await camera.get_images()
    pil = viam_to_pil_image(images[0])
    return cv2.cvtColor(np.array(pil.convert("RGB")), cv2.COLOR_RGB2BGR)


async def scan_scene(camera) -> dict:
    """LLM-tool-friendly: returns JSON-serializable scene description."""
    frame = await grab_frame(camera)
    objects = detect_objects(frame)
    height, width = frame.shape[:2]
    return {"summary": summarize(objects), "image_size_px": [width, height], "objects": objects}