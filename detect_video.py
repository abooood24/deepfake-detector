"""Score one video: per-frame fake probability, video verdict, and a Grad-CAM/occlusion panel.

    python detect_video.py --video some_clip.mp4 --checkpoint results/deepfake_efficientnet_b0.pt
"""
import argparse
import cv2
import numpy as np
import torch
from PIL import Image

from src.data import build_transforms
from src.faces import FaceCropper, sample_frames
from src.models import build_model, target_layer
from src.interpret import GradCAM, occlusion_map, overlay


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--video", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--detector", default="haar", choices=["haar", "yunet", "center"])
    ap.add_argument("--explain", default="results/explain.jpg")
    args = ap.parse_args()
    ck = torch.load(args.checkpoint, map_location="cpu")
    model = build_model(ck["backbone"], 2, pretrained=False, freeze=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    fake = ck["classes"].index("fake")
    tf = build_transforms(ck["size"], train=False)
    crop = FaceCropper(args.detector)
    cam = GradCAM(model, target_layer(model))
    probs, panels = [], []
    for f in sample_frames(args.video, 10, 32):
        face = crop.crop(f, ck["size"])
        if face is None:
            continue
        x = tf(Image.fromarray(face[..., ::-1])).unsqueeze(0)
        with torch.no_grad():
            p = torch.softmax(model(x), 1)[0, fake].item()
        probs.append(p)
        if len(panels) < 4:
            heat, _ = cam(x, fake)
            occ = occlusion_map(model, x, fake, patch=ck["size"] // 7, stride=ck["size"] // 14)
            rgb = cv2.resize(face, (ck["size"], ck["size"]))[..., ::-1]
            panels.append(np.hstack([rgb, overlay(rgb, heat), overlay(rgb, occ)])[..., ::-1])
    if not probs:
        raise SystemExit("no faces found")
    probs = np.array(probs)
    verdict = "FAKE" if (probs > 0.5).mean() > 0.5 else "REAL"
    print(f"{len(probs)} face frames | mean fake prob {probs.mean():.2f} | "
          f"{(probs > 0.5).sum()}/{len(probs)} frames flagged | verdict (majority vote): {verdict}")
    cv2.imwrite(args.explain, np.vstack(panels))
    print(f"evidence maps (face | Grad-CAM | occlusion) -> {args.explain}")


if __name__ == "__main__":
    main()
