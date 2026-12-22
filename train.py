"""Train the real-vs-fake face classifier (transfer learning) and evaluate per frame AND per video.

    python train.py --faces data/faces --backbone efficientnet_b0 --epochs 8 --output results/
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

from src.data import load_splits, make_loaders
from src.engine import fit, predict, report
from src.models import build_model, unfreeze_last


def video_level(dataset, y, probs, fake_idx):
    """Aggregate frame predictions per video: majority vote and mean fake-probability."""
    paths = [p for p, _ in dataset.samples]
    per = defaultdict(list)
    for p, yy, pr in zip(paths, y, probs):
        vid = Path(p).name.split("__f")[0] + "|" + Path(p).parent.name
        per[vid].append((yy, pr[fake_idx]))
    vy, vote, mean = [], [], []
    for vid, items in per.items():
        labels = [a for a, _ in items]
        fp = np.array([b for _, b in items])
        vy.append(labels[0])
        vote.append(fake_idx if (fp > 0.5).mean() > 0.5 else 1 - fake_idx)
        mean.append(fp.mean())
    vy, vote, mean = np.array(vy), np.array(vote), np.array(mean)
    acc_vote = (vote == vy).mean()
    acc_mean = ((np.where(mean > 0.5, fake_idx, 1 - fake_idx)) == vy).mean()
    return len(vy), acc_vote, acc_mean


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--faces", required=True, help="output of extract_faces.py (train/val/test)")
    ap.add_argument("--backbone", default="efficientnet_b0", choices=["mobilenet_v3", "resnet18", "resnet50", "efficientnet_b0"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--finetune-epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--output", default="results")
    args = ap.parse_args()
    torch.manual_seed(0)
    sets, classes = load_splits(args.faces, args.size)
    fake_idx = classes.index("fake")
    loaders = make_loaders(sets, args.batch_size, balanced=True, workers=args.workers)
    model = build_model(args.backbone, 2, pretrained=not args.no_pretrained, freeze=not args.no_pretrained)
    model, hist = fit(model, loaders, args.epochs, args.lr)
    if args.finetune_epochs and not args.no_pretrained:
        unfreeze_last(model, 2)
        model, h2 = fit(model, loaders, args.finetune_epochs, args.lr / 10)
        hist += h2
    out = Path(args.output)
    y, probs = predict(model, loaders["test"])
    res = report(y, probs, classes, out, f"frames_{args.backbone}")
    n_vid, acc_vote, acc_mean = video_level(sets["test"], y, probs, fake_idx)
    res.update(video_count=n_vid, video_acc_majority=acc_vote, video_acc_mean_prob=acc_mean)
    (out / f"metrics_frames_{args.backbone}.json").write_text(json.dumps(res, indent=1))
    torch.save({"state_dict": model.state_dict(), "classes": classes, "backbone": args.backbone,
                "size": args.size}, out / f"deepfake_{args.backbone}.pt")
    print(f"FRAME accuracy {100 * res['accuracy']:.1f}%  AUC {res.get('roc_auc', float('nan')):.3f}")
    print(f"VIDEO accuracy over {n_vid} videos: majority vote {100 * acc_vote:.1f}%, mean prob {100 * acc_mean:.1f}%")


if __name__ == "__main__":
    main()
