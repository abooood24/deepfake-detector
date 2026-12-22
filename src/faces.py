"""Face detection and cropping from video frames (classical Haar cascade, or YuNet if available)."""
from pathlib import Path
import numpy as np
import cv2


class FaceCropper:
    """detector: 'haar' (ships with OpenCV), 'yunet' (needs face_detection_yunet_2023mar.onnx from the
    OpenCV Zoo), or 'center' (no detection: centre crop, for pre-cropped datasets / smoke tests)."""

    def __init__(self, detector="haar", yunet_model="models/face_detection_yunet_2023mar.onnx", margin=0.3):
        self.kind, self.margin = detector, margin
        if detector == "haar":
            self.det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        elif detector == "yunet":
            if not Path(yunet_model).exists():
                raise FileNotFoundError(f"download YuNet to {yunet_model} (github.com/opencv/opencv_zoo)")
            self.det = cv2.FaceDetectorYN.create(yunet_model, "", (320, 320), 0.8)

    def boxes(self, bgr):
        h, w = bgr.shape[:2]
        if self.kind == "center":
            s = int(0.6 * min(h, w))
            return [((w - s) // 2, (h - s) // 2, s, s)]
        if self.kind == "haar":
            gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
            found = self.det.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
            return [tuple(map(int, b)) for b in found] if len(found) else []
        self.det.setInputSize((w, h))
        _, faces = self.det.detect(bgr)
        return [] if faces is None else [tuple(map(int, f[:4])) for f in faces]

    def crop(self, bgr, size=224):
        """Largest face, enlarged by `margin` (blending artefacts live at the face border)."""
        b = self.boxes(bgr)
        if not b:
            return None
        x, y, w, h = max(b, key=lambda r: r[2] * r[3])
        m = int(self.margin * max(w, h))
        H, W = bgr.shape[:2]
        x0, y0, x1, y1 = max(0, x - m), max(0, y - m), min(W, x + w + m), min(H, y + h + m)
        return cv2.resize(bgr[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)


def sample_frames(video_path, every_n=10, max_frames=32):
    cap = cv2.VideoCapture(str(video_path))
    frames, k = [], 0
    while len(frames) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        if k % every_n == 0:
            frames.append(f)
        k += 1
    cap.release()
    return frames
