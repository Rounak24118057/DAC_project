"""Classical copy-move forgery detector: SIFT keypoints + self-matching + RANSAC.

No training is involved. The idea: a pasted region creates a second copy of the same
pixels, so keypoints inside the copy have near-identical SIFT descriptors to keypoints in
the original, and every such pair is related by the *same* geometric transform.
"""
import cv2
import numpy as np


def detect_copy_move(img_bgr, contrast_thr=0.01, ratio=0.7, min_dist=40.0, ransac_thr=3.0):
    """Return (n_inliers, mask).

    n_inliers : number of keypoint pairs that agree on ONE similarity transform (the evidence).
    mask      : uint8 0/1 array, same H x W as the input, covering both copies.
    """
    H, W = img_bgr.shape[:2]
    mask = np.zeros((H, W), np.uint8)

    # 0. Grayscale + CLAHE (evens out brightness edits); upscale small images for more keypoints.
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    s = 2.0 if max(H, W) < 1024 else 1.0
    if s != 1.0:
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)

    # 1. Keypoints + 128-number SIFT descriptors.
    sift = cv2.SIFT_create(nfeatures=8000, contrastThreshold=contrast_thr)
    kps, des = sift.detectAndCompute(gray, None)
    if des is None or len(kps) < 10:
        return 0, mask

    # 2. Match the image against ITSELF. k=3 because each keypoint's best match is itself.
    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des, des, k=3)

    src, dst = [], []
    for m in knn:
        if len(m) < 3:
            continue
        twin, runner_up = m[1], m[2]
        # 3. Lowe's ratio test: the twin must be clearly closer than the next candidate.
        if twin.distance < ratio * runner_up.distance:
            p1 = np.array(kps[twin.queryIdx].pt)
            p2 = np.array(kps[twin.trainIdx].pt)
            # 4. Twins must be far apart (otherwise it is just the same local structure).
            if np.linalg.norm(p1 - p2) > min_dist * s:
                if (p1[0], p1[1]) > (p2[0], p2[1]):  # A->B and B->A are the same pair
                    p1, p2 = p2, p1
                src.append(p1)
                dst.append(p2)

    if len(src) < 4:
        return 0, mask
    src, dst = np.float32(src), np.float32(dst)

    # 5. RANSAC: how many pairs agree on a single shift/rotation/scale?
    M, inl = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=ransac_thr * s)
    if M is None or inl is None:
        return 0, mask
    inl = inl.ravel().astype(bool)
    n_inliers = int(inl.sum())

    # Reject physically implausible transforms (a paste is not shrunk/grown 10x).
    scale = np.sqrt(abs(np.linalg.det(M[:, :2])))
    if not (0.25 < scale < 4.0):
        return 0, mask

    # 6. Mask = convex hull around the inliers of each copy (+ small dilation).
    if n_inliers >= 4:
        for pts in (src[inl], dst[inl]):
            pts = (pts / s).astype(np.int32)
            if len(pts) >= 3:
                cv2.fillConvexPoly(mask, cv2.convexHull(pts), 1)
        mask = cv2.dilate(mask, np.ones((9, 9), np.uint8))
    return n_inliers, mask


def predict_mask(img_bgr, min_inliers=10, **kw):
    """Image-level decision: all-zero mask ("authentic") unless enough pairs agree."""
    n, mask = detect_copy_move(img_bgr, **kw)
    return mask if n >= min_inliers else np.zeros_like(mask)


if __name__ == "__main__":
    import sys
    img = cv2.imread(sys.argv[1])
    n, mask = detect_copy_move(img)
    print(f"inliers={n}  forged={'yes' if n >= 10 else 'no'}  mask_pixels={int(mask.sum())}")
    if len(sys.argv) > 2:
        out = img.copy()
        out[mask > 0] = (0.5 * out[mask > 0] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
        cv2.imwrite(sys.argv[2], out)
