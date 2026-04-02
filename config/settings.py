"""
Yapılandırma Dosyası
"""

# ─── Kumaş Delik Tespiti Ayarları ──────────────────────────────
FABRIC = {
    # Delik tespiti — HoughCircles (ikincil kaynak; blob ile merge edilir)
    "hole_hough_dp": 1.5,
    "hole_hough_min_dist": 30,
    "hole_hough_param1": 60,
    "hole_hough_param2": 60,
    "hole_min_radius": 8,
    "hole_max_radius": 20,
    "hole_merge_radius": 25,

    # SimpleBlobDetector (birincil kaynak — daha güvenilir)
    "blob_min_area": 150,
    "blob_max_area": 4000,
    "blob_min_circularity": 0.75,
    "blob_min_convexity": 0.88,
    "blob_min_inertia": 0.60,
}
