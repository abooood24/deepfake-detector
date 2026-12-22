"""Turn a video dataset into face crops, grouped by video so splits never leak.

Input layout:  <videos>/real/*.mp4  and  <videos>/fake/*.mp4
Output layout: <out>/<split>/<real|fake>/<video_id>__f<k>.jpg   (split is per VIDEO, 70/15/15)

    python extract_faces.py --videos data/videos --out data/faces --every 10 --max-frames 32
"""
import argparse
from pathlib import Path
import numpy as np
import cv2

from src.faces import FaceCropper, sample_frames

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--detector", default="haar", choices=["haar", "yunet", "center"])
    ap.add_argument("--every", type=int, default=10, help="take every N-th frame")
    ap.add_argument("--max-frames", type=int, default=32)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    crop = FaceCropper(args.detector)
    rng = np.random.default_rng(args.seed)
    stats = {}
    for label in ("real", "fake"):
        vids = sorted(p for p in (Path(args.videos) / label).iterdir() if p.suffix.lower() in VIDEO_EXTS)
        order = rng.permutation(len(vids))
        n_te, n_va = int(round(0.15 * len(vids))), int(round(0.15 * len(vids)))
        split_of = {}
        for r, i in enumerate(order):
            split_of[vids[i]] = "test" if r < n_te else "val" if r < n_te + n_va else "train"
        for v in vids:
            d = Path(args.out) / split_of[v] / label
            d.mkdir(parents=True, exist_ok=True)
            n = 0
            for k, f in enumerate(sample_frames(v, args.every, args.max_frames)):
                face = crop.crop(f, args.size)
                if face is not None:
                    cv2.imwrite(str(d / f"{v.stem}__f{k:03d}.jpg"), face, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    n += 1
            stats.setdefault((split_of[v], label), [0, 0])
            stats[(split_of[v], label)][0] += 1
            stats[(split_of[v], label)][1] += n
    for (s, l), (nv, nf) in sorted(stats.items()):
        print(f"{s:5s} {l:4s}: {nv} videos, {nf} face crops")


if __name__ == "__main__":
    main()
