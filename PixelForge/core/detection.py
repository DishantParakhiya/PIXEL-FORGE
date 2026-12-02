"""Module 11 - finding things: contours, lines, circles, corners, keypoints.

These are the operations that stop being "make the picture look different"
and start answering questions: how many objects are there, where are the
straight edges, which points would a tracker lock onto.

Every function returns a BGR overlay drawn on the original image plus a note
carrying the count, so the result reads as an answer and not just a picture.
"""
from __future__ import annotations

import cv2
import numpy as np

from .utils import odd, to_bgr, to_gray

SAFE = (42, 80, 226)        # #e2502a in BGR, the interface accent
AMBER = (51, 183, 247)      # #f7b733 in BGR
PAPER = (217, 234, 241)     # #f1ead9 in BGR
CYAN = (255, 180, 127)      # #7fb4ff in BGR

DRAW_MODES = ("Outlines", "Bounding boxes", "Rotated boxes", "Convex hulls", "Filled")


def _binary(gray: np.ndarray, method: str, invert: bool) -> np.ndarray:
    kind = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    if method == "Adaptive":
        return cv2.adaptiveThreshold(cv2.medianBlur(gray, 5), 255,
                                     cv2.ADAPTIVE_THRESH_GAUSSIAN_C, kind, 31, 7)
    if method == "Canny":
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.4), 60, 150)
        return cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    _, out = cv2.threshold(gray, 0, 255, kind + cv2.THRESH_OTSU)
    return out


def contours(img: np.ndarray, method: str = "Otsu", min_area: float = 0.2, draw: str = "Outlines",
             invert: bool = False, label: bool = True):
    """Trace connected shapes and count them.

    ``min_area`` is a percentage of the frame, which filters out speckle
    without needing a pixel count that changes with the image size.
    """
    bgr = to_bgr(img)
    gray = to_gray(bgr)
    binary = _binary(gray, method, invert)
    found, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    floor = float(min_area) / 100.0 * gray.size
    kept = [c for c in found if cv2.contourArea(c) >= floor]
    kept.sort(key=cv2.contourArea, reverse=True)

    overlay = bgr.copy()
    for i, contour in enumerate(kept):
        if draw == "Bounding boxes":
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(overlay, (x, y), (x + w, y + h), SAFE, 2)
        elif draw == "Rotated boxes":
            box = np.intp(cv2.boxPoints(cv2.minAreaRect(contour)))
            cv2.drawContours(overlay, [box], 0, SAFE, 2)
        elif draw == "Convex hulls":
            cv2.drawContours(overlay, [cv2.convexHull(contour)], 0, SAFE, 2)
        elif draw == "Filled":
            cv2.drawContours(overlay, [contour], 0, AMBER, -1)
            cv2.drawContours(overlay, [contour], 0, SAFE, 2)
        else:
            cv2.drawContours(overlay, [contour], 0, SAFE, 2)
        if label and i < 60:
            moments = cv2.moments(contour)
            if moments["m00"] > 0:
                cx, cy = int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"])
                cv2.putText(overlay, str(i + 1), (cx - 6, cy + 6), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, PAPER, 2, cv2.LINE_AA)
    total = sum(cv2.contourArea(c) for c in kept)
    coverage = total / gray.size * 100
    return overlay, f"{len(kept)} objects, {coverage:.1f}% of the frame"


def measure(img: np.ndarray, method: str = "Otsu", min_area: float = 0.2,
            invert: bool = False) -> list[dict]:
    """Per-object measurements, for the table under the Detect view."""
    gray = to_gray(to_bgr(img))
    binary = _binary(gray, method, invert)
    found, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    floor = float(min_area) / 100.0 * gray.size
    rows = []
    for contour in sorted(found, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(contour)
        if area < floor:
            continue
        perimeter = cv2.arcLength(contour, True)
        x, y, w, h = cv2.boundingRect(contour)
        hull = cv2.contourArea(cv2.convexHull(contour))
        rows.append({
            "#": len(rows) + 1,
            "area px": int(area),
            "perimeter px": int(perimeter),
            "width": w,
            "height": h,
            "aspect": round(w / max(h, 1), 2),
            # 1.0 is a perfect circle; it falls away as the outline gets ragged
            "circularity": round(4 * np.pi * area / max(perimeter ** 2, 1e-6), 3),
            "solidity": round(area / max(hull, 1e-6), 3),
        })
    return rows[:60]


def hough_lines(img: np.ndarray, low: int = 60, high: int = 150, threshold: int = 80,
                min_length: int = 40, max_gap: int = 10):
    """Probabilistic Hough transform: straight segments, drawn over the photo."""
    bgr = to_bgr(img)
    edges = cv2.Canny(cv2.GaussianBlur(to_gray(bgr), (5, 5), 1.4), int(low), int(high))
    found = cv2.HoughLinesP(edges, 1, np.pi / 180, int(threshold),
                            minLineLength=int(min_length), maxLineGap=int(max_gap))
    # OpenCV 4 returns (N, 1, 4) and OpenCV 5 returns (N, 4); flatten to one shape
    segments = np.empty((0, 4), np.int32) if found is None else np.asarray(found).reshape(-1, 4)
    overlay = cv2.addWeighted(bgr, 0.65, cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR), 0.35, 0)
    for x1, y1, x2, y2 in segments[:400]:
        cv2.line(overlay, (int(x1), int(y1)), (int(x2), int(y2)), SAFE, 2, cv2.LINE_AA)
    return overlay, f"{len(segments)} line segments"


def hough_circles(img: np.ndarray, min_dist: int = 30, param1: int = 120, param2: int = 40,
                  min_radius: int = 10, max_radius: int = 120):
    """Circle Hough transform. Tuned by eye: param2 is the sensitivity dial."""
    bgr = to_bgr(img)
    gray = cv2.medianBlur(to_gray(bgr), 5)
    found = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(1, int(min_dist)),
                             param1=max(1, int(param1)), param2=max(1, int(param2)),
                             minRadius=int(min_radius), maxRadius=int(max_radius))
    circles = np.empty((0, 3)) if found is None else np.asarray(found).reshape(-1, 3)
    overlay = bgr.copy()
    for i, (x, y, r) in enumerate(np.around(circles[:200]).astype(int)):
        cv2.circle(overlay, (x, y), r, SAFE, 2, cv2.LINE_AA)
        cv2.circle(overlay, (x, y), 2, AMBER, 3, cv2.LINE_AA)
        cv2.putText(overlay, str(i + 1), (x - 6, y - r - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, PAPER, 1, cv2.LINE_AA)
    return overlay, f"{len(circles)} circles"


def harris(img: np.ndarray, block: int = 2, ksize: int = 3, k: float = 0.04,
           sensitivity: float = 1.0):
    """Harris corner response, with the strongest responses marked.

    R = det(M) - k * trace(M)^2, where M is the windowed gradient covariance.
    A corner is a point where intensity changes in *both* directions.
    """
    bgr = to_bgr(img)
    gray = np.float32(to_gray(bgr))
    response = cv2.cornerHarris(gray, max(2, int(block)), odd(ksize, 3), float(k))
    response = cv2.dilate(response, None)
    cut = response.max() * (0.01 * float(sensitivity))
    hits = response > cut
    overlay = bgr.copy()
    overlay[hits] = SAFE
    return overlay, f"{int(hits.sum())} corner pixels above threshold"


def shi_tomasi(img: np.ndarray, max_corners: int = 150, quality: float = 0.01,
               min_distance: int = 10):
    """Good Features To Track: the Harris idea, scored by the smaller eigenvalue."""
    bgr = to_bgr(img)
    points = cv2.goodFeaturesToTrack(to_gray(bgr), int(max_corners), max(float(quality), 1e-4),
                                     max(1, int(min_distance)))
    overlay = bgr.copy()
    count = 0 if points is None else len(points)
    for point in (points if points is not None else []):
        x, y = point.ravel()
        cv2.circle(overlay, (int(x), int(y)), 5, SAFE, 2, cv2.LINE_AA)
    return overlay, f"{count} tracked corners"


def orb(img: np.ndarray, features: int = 400, rich: bool = True):
    """ORB keypoints: FAST corners plus a rotation-aware BRIEF descriptor."""
    bgr = to_bgr(img)
    detector = cv2.ORB_create(nfeatures=max(10, int(features)))
    keypoints = detector.detect(to_gray(bgr), None)
    flags = cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS if rich else 0
    overlay = cv2.drawKeypoints(bgr, keypoints, None, color=AMBER, flags=flags)
    return overlay, f"{len(keypoints)} keypoints"


def blob_watershed(img: np.ndarray, open_size: int = 3, distance: float = 0.45):
    """Watershed separation: splits objects that touch, which contours cannot.

    The distance transform finds each object's core, those cores become
    labelled seeds, and watershed floods outward until the fronts collide.
    """
    bgr = to_bgr(img)
    gray = to_gray(bgr)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    kernel = np.ones((odd(open_size, 3), odd(open_size, 3)), np.uint8)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    background = cv2.dilate(opened, kernel, iterations=3)
    dist = cv2.distanceTransform(opened, cv2.DIST_L2, 5)
    _, foreground = cv2.threshold(dist, float(distance) * dist.max(), 255, 0)
    foreground = np.uint8(foreground)
    unknown = cv2.subtract(background, foreground)
    count, markers = cv2.connectedComponents(foreground)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(bgr.copy(), markers)
    overlay = bgr.copy()
    overlay[markers == -1] = SAFE
    return overlay, f"{max(count - 1, 0)} separated regions"
