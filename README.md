# Detecting Copy-Move Forgery in Biomedical Images

Finding duplicated regions in scientific figures with classical computer vision (SIFT + RANSAC), and comparing it with two learned baselines (a YOLO classifier and a U-Net segmenter).

This is a student project built on the Kaggle competition
[Recod.ai/LUC – Scientific Image Forgery Detection](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection).
The competition is closed, so everything here is evaluated on our own held-out split of the training data, **not** on the official leaderboard.

---

## TL;DR

| Approach | Needs training? | What it does | Result on our split |
|---|---|---|---|
| YOLOv8n classifier | yes | forged vs. authentic (image level) | **56.6 %** accuracy; the validation set is 54 % forged, so this is barely above always guessing "forged" |
| SIFT + RANSAC (classical) | **no** | finds duplicated regions inside one image | **~72 %** accuracy on a 100-image validation sample; pixel Dice 0.367 and **precision 0.94** on the 560-image forged-only holdout |
| ResNet-18 U-Net | yes | pixel mask of forged regions | Dice **0.421** on the 560-image forged-only holdout (precision 0.54, recall 0.45); still improving when we stopped at 10 epochs |

Main takeaways:

1. A standard image classifier answers the wrong question. It learns what an image *contains*, but copy-move forgery is about whether two parts of the *same image match each other*.
2. SIFT matching needs no training and produces very few false alarms (precision 0.94), but it misses low-texture duplicates (recall 0.33).
3. Our U-Net found more of the forged area (higher Dice) at the cost of many more false-positive pixels. We did not measure it on authentic images, so we can't say how often it flags clean images.

See [Results and caveats](#results-and-caveats) before quoting any of these numbers; the three rows were measured on different subsets.

---

## 1. Background

**Copy-move forgery** means a region of an image is copied and pasted somewhere else *in the same image*, to fabricate or hide results. In a biomedical figure that might be a cluster of cells duplicated to look like extra samples, or a band in a Western blot cloned to fake a repeated result.

Inappropriate image duplication is a documented problem in published research (see Bik et al. 2016 in [References](#references)). Manual review does not scale, and forensic tools built for ordinary photos struggle with the noisy, repetitive texture of microscopy images.

A forged region is detectable because **copy-paste duplicates the pixel values**. Natural images almost never contain two regions that are identical at the pixel level (every cell differs, sensor noise differs), but a copied region has exactly that property, perhaps rotated, resized or brightened.

> Note: this is different from *splicing*, where a patch comes from a *different* photo. A splice leaves no twin inside the image, so matching-based methods like ours do not apply to it.

## 2. Data

From the competition: real, confirmed forgeries from retracted papers.

| Source | Images | Masks |
|---|---|---|
| `train_images/authentic` | 2,377 | – |
| `train_images/forged` | 2,751 | 2,751 (`.npy`, one array per image, possibly several regions) |
| `supplemental_images` | 48 | 48 (multi-panel figures, closest to the hidden test data) |
| `test_images` | 1 (placeholder; the real test set is hidden) | – |

The data is **not included** in this repository (size and competition rules). Download it from the competition page and place it next to the notebook.

## 3. What we did

### 3.1 Baseline: YOLOv8n classification, and why it failed

We trained `yolov8n-cls` (forged vs. authentic) at 320 px for 10 epochs on 4,140 training images and validated on 1,036. Validation accuracy stayed at 53–57 %.

Likely reasons (consistent with what the top Kaggle solutions report):

- **Wrong question.** A classifier learns appearance, not "region A equals region B".
- **Resizing destroys evidence.** Shrinking to 320 px blurs the exact pixel duplication.
- **Augmentation destroys evidence.** Crops, scaling and flips can remove or distort one of the two copies.

We did not run a controlled ablation of these three, so they are explanations, not measured causes.

### 3.2 Classical method: SIFT + RANSAC (no training)

Code: [`src/sift_copy_move.py`](src/sift_copy_move.py)

SIFT (Scale-Invariant Feature Transform) picks distinctive keypoints and describes each with a 128-number fingerprint that is stable under rotation, scaling and brightness change. Our pipeline:

```
image
  → grayscale + CLAHE (cancel brightness edits), upscale 2× if small
  → SIFT keypoints + 128-d descriptors
  → match every descriptor against the SAME image (skip each point's match with itself)
  → keep "twins": best match clearly better than the runner-up (Lowe ratio test, 0.7)
  → keep only twins that are far apart (> 40 px)
  → RANSAC (estimateAffinePartial2D): do many twins agree on ONE shift/rotation/scale?
  → reject implausible transforms (scale outside 0.25–4×)
  → if inliers ≥ threshold → forged; mask = convex hull around each copy's inliers
    otherwise → authentic
```

Why a single high-similarity pair is not enough: natural look-alikes exist (many similar cells, repeated texture). A real paste moves *dozens* of keypoints by the *same* transform, and RANSAC measures exactly that agreement. The decision threshold on the inlier count trades recall for false alarms (table in [Results](#results-and-caveats)).

A quick sanity check on a synthetic image (random smooth texture, one 100×100 patch pasted elsewhere): 278 inliers on the forged image vs. 4 on the untouched one.

### 3.3 Learned segmentation: ResNet-18 U-Net

Code: [`notebooks/final_forgery_detection_submission.ipynb`](notebooks/final_forgery_detection_submission.ipynb)

ImageNet-pretrained ResNet-18 encoder with a convolutional decoder, trained with BCE + Dice loss (`pos_weight=5`), cosine LR schedule and early stopping, at 512×512, for 10 epochs on CPU (~15 min/epoch). Authentic images get an all-zero target mask. Predictions are cleaned with connected-component filtering.

### 3.4 Final notebook

The notebook builds the dataset in memory, compares both methods on the same holdout, picks the better one by mean Dice, and writes an RLE `submission.csv`. Because the local `test_images/` folder contains only one placeholder image, that submission is a format check, not a scored result.

## Results and caveats

**Image-level (forged vs. authentic)**

| Method | Evaluated on | Accuracy | Forged recall | Authentic correct |
|---|---|---|---|---|
| YOLOv8n-cls | 1,036 val images (54 % forged) | 0.566 | not computed | not computed |
| SIFT, ≥ 10 inliers | 100-image val sample | 0.72 | 0.58 | 0.88 |
| SIFT, ≥ 4 inliers | same 100 images | 0.65 | 0.85 | 0.44 |
| SIFT, ≥ 15 inliers | same 100 images | 0.71 | 0.48 | 0.96 |

**Pixel-level (forged + supplemental images only, 560-image holdout, final notebook, SIFT threshold = 15 inliers)**

| Method | Dice | IoU | Precision | Recall | False-positive area | s / image |
|---|---|---|---|---|---|---|
| ResNet-18 U-Net | 0.421 | 0.306 | 0.536 | 0.449 | 2.9 % | 0.12 |
| SIFT + RANSAC | 0.367 | 0.307 | 0.938 | 0.335 | 0.4 % | 0.39 |

Things to keep in mind:

- **Different subsets.** The image-level numbers include authentic images; the pixel-level numbers deliberately exclude them. Don't compare across the two tables. The YOLO and SIFT image-level numbers also come from different sample sizes (1,036 vs. 100), so a one-image difference moves the SIFT figure by one point.
- **Threshold tuned on the evaluation sample.** The inlier threshold was chosen by looking at the same 100 images, so the SIFT image-level numbers are slightly optimistic. Differences of ≈ 3 points between settings are within noise.
- **Not the official metric.** The competition uses an instance-level F1 variant; we report pixel Dice/IoU. Our numbers are not comparable to leaderboard scores.
- **U-Net is under-trained.** Validation Dice was still rising at epoch 10 (0.17 → 0.37), so we only know a lower bound on what it could do. We also did not evaluate it on authentic images, and the holdout has only 10 supplemental figures, so we can't say how it handles the multi-panel figures the top solutions found difficult.
- **Loosening SIFT did not help.** Lowering the contrast threshold and raising the ratio (more keypoints) made image-level accuracy *worse* with our single-RANSAC design, probably because extra coincidental matches outvote the real copy. The winners avoid this with local RANSAC and clustering, which we did not implement.

## 4. What the top solutions did, and how we differ

Both top-3 write-ups report that **no trained forgery detector** was used for the decision; both tried and abandoned deep segmentation models. They used SIFT matching plus heavy engineering around it.

| | 2nd place (`shiba-inu`) | 3rd place (`CoreyJamesLevinson`) | **This project** |
|---|---|---|---|
| Panel detection | YOLOv8-m ×5 ensemble trained on synthetic layouts, WBF | SAM 3 with text prompts, plus fixed crops as fallback | **None** (whole image) |
| Text/graph handling | YOLOv8-m text detector; graphs excluded | Text and arrows detected and blurred | **None** |
| Pre-processing | upscale 4× if < 1024 px | CLAHE | CLAHE, upscale 2× if < 1024 px |
| SIFT contrast threshold | 0.001 | not stated in the text we had | 0.01 (tested 0.005: no clear gain) |
| Matching | G2NN (adaptive cut-off) + FLANN KD-tree | FLANN + Lowe ratio test | Brute-force + fixed Lowe ratio 0.7 |
| Geometric verification | local-region RANSAC + global RANSAC with HDBSCAN; H-matrix filtering; per-image-type thresholds | RANSAC (homography) | **One global** RANSAC (partial affine), scale filter |
| Mask | two-stage cluster merging, convex hull refined by transform error, bidirectional refinement | tight bounding box of inlier keypoints | Convex hull + dilation, small-component removal |
| Learned model in the final system | YOLO only for panels/text | none (SAM 3 for panels) | none for SIFT; separate U-Net comparison |

What we did differently, in short:

- **Simplicity.** One short, readable function instead of a multi-stage pipeline, so the core idea is easy to follow and explain. The cost is more false alarms on text/graphs and weaker recall on low-texture images.
- **Direct comparison with learned models on one split.** We trained a YOLO classifier and a U-Net on the same data to *measure* the gap rather than only cite it. This produced one result that is not in the write-ups: our U-Net reached a higher Dice (0.42) than our simple SIFT (0.37) on the forged-only holdout, although SIFT had much higher precision. Since the write-ups' claim is about transfer to multi-panel figures, and our holdout is dominated by single-image training-set forgeries, this does not contradict them, but we haven't tested it directly.
- **Runs on a laptop.** No SAM 3, no panel/text detector training, no GPU required for the SIFT path.

## 5. Lessons learned

- **100 % accuracy with loss = 0 is a bug, not a result.** Our first YOLO run reported `found … images in 1/1 classes`: every image had been labelled the same way. Always count images per class before training.
- **Match on the path, not just the file name.** `authentic/123.png` and `forged/123.png` share a name. Our first loader matched masks by file stem and labelled every authentic image as forged; the fix was to trust the folder first and key rows by `source/label/stem`.
- **Check the environment before debugging code.** A broken NumPy install (mixed 1.x/2.x files) produced a confusing `empty_like method already has a different docstring` error; a fresh virtual environment fixed it.
- **Tune on the training split, report on validation.** Choosing the threshold on the same images you score inflates the result.

## 6. Repository layout

```
├── README.md
├── requirements.txt
├── src/
│   └── sift_copy_move.py        # standalone SIFT + RANSAC detector (CLI + function)
└── notebooks/
    └── final_forgery_detection_submission.ipynb   # dataset build, U-Net, SIFT, comparison, submission
```

## 7. How to run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# SIFT detector on a single image (writes a red overlay if you pass a second path)
python src/sift_copy_move.py path/to/image.png overlay.png
```

```python
import cv2
from src.sift_copy_move import detect_copy_move, predict_mask

img = cv2.imread("figure.png")
n_inliers, mask = detect_copy_move(img)   # evidence + mask
final = predict_mask(img, min_inliers=10) # all-zero mask = "authentic"
```

To reproduce the notebook, download the competition data, place `train_images/`, `train_masks/`, `supplemental_images/`, `supplemental_masks/` and `test_images/` next to it, and set `DATA_ROOT` in the first cells. Set `DEBUG = True` for a fast smoke test. U-Net training takes roughly 2.5 hours on CPU for 10 epochs.

## 8. Future work

- Lower the SIFT contrast threshold *together with* local RANSAC and clustering, which is where the write-ups got their gains.
- Detect and mask text/graphs; split composite figures into panels (even simple fixed crops, as in the 3rd-place fallback).
- G2NN matching in place of a fixed ratio; FLANN for speed.
- Train the U-Net longer and evaluate on authentic images and on the supplemental figures separately.
- Implement the official instance-level F1 metric and the competition's RLE multi-instance format.

## References

**Competition and top solutions**

- Kaggle competition: <https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection>
- 2nd place: *shiba-inu*, "2nd Place Solution / SIFT Matching" (Kaggle write-up) <https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection/writeups/2nd-place-solutionsift-maching>; code: <https://github.com/oshima-yoppi/luc_pub>
- 3rd place: CoreyJamesLevinson, "Solution: Public LB 8th place | Private LB 3rd place" (Kaggle write-up) <https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection/writeups/solution-public-lb-8th-place-private-lb-3rd-pla>

**Papers** (cited from memory; please verify details and add DOIs before publishing)

- D. G. Lowe. *Distinctive Image Features from Scale-Invariant Keypoints.* IJCV 60(2), 2004. (SIFT, ratio test)
- M. A. Fischler, R. C. Bolles. *Random Sample Consensus.* Communications of the ACM 24(6), 1981. (RANSAC)
- I. Amerini, L. Ballan, R. Caldelli, A. Del Bimbo, G. Serra. *A SIFT-based forensic method for copy-move attack detection and transformation recovery.* IEEE Trans. Information Forensics and Security 6(3), 2011.
- V. Christlein, C. Riess, J. Jordan, C. Riess, E. Angelopoulou. *An Evaluation of Popular Copy-Move Forgery Detection Approaches.* IEEE TIFS 7(6), 2012.
- K. Zuiderveld. *Contrast Limited Adaptive Histogram Equalization.* Graphics Gems IV, 1994. (CLAHE)
- M. Muja, D. G. Lowe. *Fast Approximate Nearest Neighbors with Automatic Algorithm Configuration.* VISAPP 2009. (FLANN)
- Y. Wu, W. Abd-Almageed, P. Natarajan. *BusterNet: Detecting Copy-Move Image Forgery with Source/Target Localization.* ECCV 2018. (named in the 3rd-place write-up as not working for them)
- E. M. Sabir et al. *BioFors: A Large Biomedical Image Forensics Dataset.* ICCV 2021. (used by the 2nd-place solution for synthetic data)
- O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015.
- K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016.
- E. M. Bik, A. Casadevall, F. C. Fang. *The Prevalence of Inappropriate Image Duplication in Biomedical Research Publications.* mBio 7(3), 2016.

**Tools**

- OpenCV SIFT / FLANN / RANSAC: <https://docs.opencv.org/>
- Ultralytics YOLOv8: <https://github.com/ultralytics/ultralytics>
- Sherloq (image forensics toolkit): <https://github.com/GuidoBartoli/sherloq>
- PhotoHolmes: <https://github.com/photoholmes/photoholmes>

## Acknowledgements

Thanks to the competition organisers (Recod.ai / LUC) and to the 2nd- and 3rd-place authors for publishing detailed write-ups, which shaped the design and the comparison in this project.
