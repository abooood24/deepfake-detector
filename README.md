# Deepfake / Face-Swap Frame Detector

Decides whether the face in a video is real or manipulated (face swap / reenactment). Faces are detected and cropped from sampled frames, a transfer-learned CNN scores each crop, and the frame scores are combined into one verdict per video. Grad-CAM and occlusion maps show *where* in the face the model found its evidence. This mirrors the department's deepfake-detection research.

![demo](results/demo.jpg)

*Smoke test on a synthetic "fake" clip. Columns: face crop, Grad-CAM, occlusion map (red = hiding this region lowers the fake score most).*

## Results
| Setting | Frame accuracy | Frame AUC | Video accuracy (majority vote) |
|---|---|---|---|
| Synthetic smoke test (40 drawn clips with a blending artefact, 6 test videos) | 100% | 1.000 | 6/6 |
| FaceForensics++ c23 (or Celeb-DF v2), EfficientNet-B0 | _run `train.py`_ | | |

The synthetic set is deliberately easy and only proves the full pipeline works (extract → train → video-level verdict → evidence maps). Real-data numbers go in the second row.

## Pipeline
1. **Frame sampling**: every N-th frame, up to 32 per video.
2. **Face detection/cropping**: OpenCV Haar cascade (classical, ships with OpenCV) or YuNet (CNN detector from the OpenCV Zoo), with a 30% margin because blending seams sit at the face border.
3. **Split by video, not by frame** (70/15/15): frames of one video are near-identical, so a frame-level split would leak and inflate accuracy.
4. **Transfer learning**: EfficientNet-B0 / ResNet / MobileNetV3 with a frozen ImageNet backbone and a new 2-class head, then optional fine-tuning of the last blocks; class-balanced sampling.
5. **Evaluation**: frame-level accuracy, ROC-AUC and confusion matrix, then **video-level** verdict by majority vote and by mean fake probability.
6. Stretch goal: **Grad-CAM** and **occlusion maps** (Week 12) on the face crops.

## How to run
```bash
git clone https://github.com/<username>/deepfake-detector
cd deepfake-detector
pip install -r requirements.txt

# offline smoke test (drawn faces -> --detector center)
python samples/make_samples.py
python extract_faces.py --videos samples/videos --out data/faces_smoke --detector center --every 6 --max-frames 10
python train.py --faces data/faces_smoke --backbone resnet18 --epochs 10 --size 112 --lr 3e-4 --no-pretrained --output results/smoke
python detect_video.py --video samples/videos/fake/fake_00.mp4 --checkpoint results/smoke/deepfake_resnet18.pt --detector center

# real data: put videos in data/videos/real/ and data/videos/fake/
python extract_faces.py --videos data/videos --out data/faces --detector haar
python train.py --faces data/faces --backbone efficientnet_b0 --epochs 8 --finetune-epochs 4 --output results/
python detect_video.py --video suspicious.mp4 --checkpoint results/deepfake_efficientnet_b0.pt
```
Use a GPU runtime (e.g. Google Colab) for real data.

## Data and ethics
- **FaceForensics++** needs a signed access request; **Celeb-DF v2** and the **DFDC** preview have their own terms. Read the licence before starting, never commit the videos or face crops (they are in `.gitignore`), and only show faces in your README that the licence allows.
- Report the compression level (raw / c23 / c40) you trained on: detectors that look perfect on raw video often fail on compressed social-media copies. Testing across datasets (train FF++, test Celeb-DF) is a strong extra experiment.

## Project structure
```
extract_faces.py     video -> face crops, split per video
train.py             transfer learning + frame- and video-level evaluation
detect_video.py      verdict for one video + Grad-CAM/occlusion panel
src/faces.py         Haar / YuNet / centre-crop face cropper, frame sampling
src/models.py        backbones and heads        src/engine.py    training, metrics
src/interpret.py     Grad-CAM, occlusion        src/data.py      loading, balanced sampling
```

## Built with
Python · PyTorch · torchvision · OpenCV · scikit-learn — CSE381 Computer Vision, MSA University
