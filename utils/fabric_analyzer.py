"""
utils/fabric_analyzer.py
─────────────────────────
Kumaş fotoğrafından delikleri tespit eder.
"""

import cv2
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from config.settings import FABRIC


def detect_fabric_holes(fabric_img: np.ndarray) -> list[dict]:
    """
    Kumaştaki delikleri çift yöntemle tespit et ve merge et.

    SimpleBlobDetector birincil kaynak (daha güvenilir, az yanlış pozitif).
    HoughCircles ikincil kaynak (ek tespit için).

    Her delik dict'i:
      x, y, r, confidence (kaç yöntem tespit etti)
    """
    gray = cv2.cvtColor(fabric_img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # ── SimpleBlobDetector (BİRİNCİL) ─────────
    p = cv2.SimpleBlobDetector_Params()
    # Renk filtresi kapalı: delikler fotoğraf koşuluna göre gri/kahve tonunda olabilir
    p.filterByColor = False
    p.filterByArea = True
    p.minArea = float(FABRIC.get("blob_min_area", 150))
    p.maxArea = float(FABRIC.get("blob_max_area", 4000))
    p.filterByCircularity = True
    p.minCircularity = float(FABRIC.get("blob_min_circularity", 0.75))
    p.filterByConvexity = True
    p.minConvexity = float(FABRIC.get("blob_min_convexity", 0.88))
    p.filterByInertia = True
    p.minInertiaRatio = float(FABRIC.get("blob_min_inertia", 0.60))
    detector = cv2.SimpleBlobDetector_create(p)
    kps = detector.detect(gray)
    blobs = [{"x": float(kp.pt[0]), "y": float(kp.pt[1]),
               "r": float(kp.size / 2), "_src": "blob"} for kp in kps]

    # ── HoughCircles (İKİNCİL) ────────────────
    raw = cv2.HoughCircles(
        blurred, cv2.HOUGH_GRADIENT,
        dp=FABRIC["hole_hough_dp"],
        minDist=FABRIC["hole_hough_min_dist"],
        param1=FABRIC["hole_hough_param1"],
        param2=FABRIC["hole_hough_param2"],
        minRadius=FABRIC["hole_min_radius"],
        maxRadius=FABRIC["hole_max_radius"],
    )
    hough = []
    if raw is not None:
        for c in raw[0]:
            hough.append({"x": float(c[0]), "y": float(c[1]),
                          "r": float(c[2]), "_src": "hough"})

    # ── Merge ─────────────────────────────────
    merged = _merge_nearby(blobs + hough,
                            radius=FABRIC["hole_merge_radius"])
    return merged


def _merge_nearby(detections: list[dict], radius: float) -> list[dict]:
    """Belirtilen yarıçap içindeki tespitleri gruplara birleştir."""
    if not detections:
        return []
    pts = np.array([[d["x"], d["y"]] for d in detections], dtype=float)
    used = np.zeros(len(detections), dtype=bool)
    result = []

    for i in range(len(detections)):
        if used[i]:
            continue
        dists = np.linalg.norm(pts - pts[i], axis=1)
        neighbors = np.where(dists < radius)[0]
        group = [detections[j] for j in neighbors]
        used[neighbors] = True
        result.append({
            "x":          float(np.mean([d["x"] for d in group])),
            "y":          float(np.mean([d["y"] for d in group])),
            "r":          float(np.mean([d["r"] for d in group])),
            "confidence": len(group),
        })
    return result
