"""Synthetic smoke-test videos: drawn 'faces'; the fake ones carry a face-swap-style blending
artefact (a re-coloured, re-blurred inner face pasted with a soft seam), which is the kind of
evidence real detectors pick up. Haar won't find drawn faces, so use --detector center.

Real data: FaceForensics++ (request access, check the licence), Celeb-DF v2, or the Kaggle
DFDC preview. Never redistribute those videos in your repo.
"""
from pathlib import Path
import numpy as np
import cv2

OUT = Path(__file__).parent / "videos"
rng = np.random.default_rng(15)
W = H = 256


def draw_face(t, skin, eye_y, mouth_w, dx):
    img = np.full((H, W, 3), (90, 110, 130), np.uint8)
    cx, cy = W // 2 + int(6 * np.sin(t / 5)) + dx, H // 2 + int(3 * np.cos(t / 7))
    cv2.ellipse(img, (cx, cy), (70, 92), 0, 0, 360, skin, -1)
    for sx in (-28, 28):
        cv2.ellipse(img, (cx + sx, cy - eye_y), (14, 8), 0, 0, 360, (250, 250, 250), -1)
        cv2.circle(img, (cx + sx + int(3 * np.sin(t / 3)), cy - eye_y), 5, (40, 30, 20), -1)
        cv2.line(img, (cx + sx - 15, cy - eye_y - 16), (cx + sx + 15, cy - eye_y - 18), (40, 40, 60), 3)
    cv2.line(img, (cx, cy - 10), (cx - 6, cy + 18), tuple(int(c * 0.8) for c in skin), 3)
    open_ = int(4 + 4 * abs(np.sin(t / 4)))
    cv2.ellipse(img, (cx, cy + 45), (mouth_w, open_), 0, 0, 360, (60, 50, 150), -1)
    return img, (cx, cy)


def swap_artifact(img, centre, strength):
    """Paste a colour-shifted, slightly blurred copy of the inner face with a soft seam."""
    cx, cy = centre
    inner = np.zeros(img.shape[:2], np.float32)
    cv2.ellipse(inner, (cx, cy + 5), (52, 68), 0, 0, 360, 1.0, -1)
    inner = cv2.GaussianBlur(inner, (0, 0), 4)[..., None]
    swapped = cv2.GaussianBlur(img, (0, 0), 1.6).astype(np.float32)
    swapped *= np.array([1.0 + strength, 1.0, 1.0 - strength])  # slight colour mismatch
    return (inner * swapped + (1 - inner) * img).clip(0, 255).astype(np.uint8)


def video(path, fake):
    skin = tuple(int(c) for c in rng.integers([90, 130, 170], [140, 180, 230]))
    eye_y, mouth_w, dx = int(rng.integers(20, 32)), int(rng.integers(18, 30)), int(rng.integers(-15, 15))
    strength = rng.uniform(0.06, 0.12)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (W, H))
    for t in range(60):
        img, c = draw_face(t, skin, eye_y, mouth_w, dx)
        if fake:
            img = swap_artifact(img, c, strength)
        img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
        vw.write(img)
    vw.release()


if __name__ == "__main__":
    for label in ("real", "fake"):
        (OUT / label).mkdir(parents=True, exist_ok=True)
        for i in range(20):
            video(OUT / label / f"{label}_{i:02d}.mp4", label == "fake")
    print("wrote 20 real + 20 fake synthetic clips to", OUT)
