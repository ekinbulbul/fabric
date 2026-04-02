"""
dxf_parser.py
─────────────
DXF dosyasından kumaş kesim parçalarını parse eder.

Her parça için çıktı:
  - piece_id          : "PCE_001" vs.
  - label             : DXF içindeki metin etiketi
  - outer_contour     : dış kontur noktaları (mm, world coords)
  - holes             : delik listesi [{center:[x,y], radius:r}, ...]
  - centroid          : parça ağırlık merkezi (mm)
  - bbox              : {xmin, xmax, ymin, ymax, width, height}
  - area              : yaklaşık alan (mm²) – bounding box tabanlı
  - hole_signature    : eşleştirme için rotation/scale-invariant fingerprint

Kullanım:
  python dxf_parser.py yerlesim.dxf              → pieces.json üretir
  python dxf_parser.py yerlesim.dxf --vis        → her parçayı görselleştirir
"""

import sys
import json
import math
import argparse
from itertools import combinations

import numpy as np
import ezdxf

# ─── DXF sabitler ────────────────────────────────────────────────────────────
OUTER_LAYER = "1"      # dış kontur
HOLE_LAYER  = "11"     # çıt delikleri (çember ≈ 41 noktalı polyline)
TEXT_LAYER  = "19"     # metin etiketleri


# ─── Yardımcı fonksiyonlar ───────────────────────────────────────────────────

def _polyline_pts(entity) -> np.ndarray:
    """LWPOLYLINE → (N, 2) numpy dizisi."""
    return np.array([(p[0], p[1]) for p in entity.get_points()], dtype=float)


def _hole_from_polyline(entity, scale, offset) -> dict:
    """
    Delik LWPOLYLINE'ından merkez + yarıçap hesapla.
    Delikler ~41 noktalı dairesel polyline olarak temsil ediliyor.
    """
    pts = _polyline_pts(entity)
    world = pts * scale + offset
    cx, cy = world.mean(axis=0)
    radii = np.linalg.norm(world - [cx, cy], axis=1)
    return {
        "center": [round(float(cx), 4), round(float(cy), 4)],
        "radius": round(float(radii.mean()), 4),
    }


def _outer_contour(block, scale, offset):
    """
    Layer 1'deki en uzun LWPOLYLINE → dış kontur.
    (Bazı parçalarda birden fazla Layer-1 polyline olabilir – en uzunu al.)
    """
    candidates = [e for e in block
                  if e.dxftype() == "LWPOLYLINE" and e.dxf.layer == OUTER_LAYER]
    if not candidates:
        return None
    longest = max(candidates, key=lambda e: len(list(e.get_points())))
    pts = _polyline_pts(longest)
    return pts * scale + offset


def _text_label(block) -> str:
    """Layer 19'daki ilk TEXT entity değeri."""
    for e in block:
        if e.dxftype() == "TEXT" and e.dxf.layer == TEXT_LAYER:
            return e.dxf.text
    return ""


# ─── Hole Signature ──────────────────────────────────────────────────────────

def compute_hole_signature(holes: list[dict]) -> dict:
    """
    Delik koordinatlarından rotation + scale + translation invariant fingerprint.

    Strateji:
    1. Merkezleri centroid'e normalize et (translation invariant).
    2. Max pairwise distance'a böl (scale invariant).
    3. Her deliğin diğerlerine olan mesafe vektörünü sırala (rotation invariant).
    4. Tüm pairwise mesafelerin sıralı listesi (global descriptor).
    5. 2'li ve 3'lü delik kombinasyonları için mini-signature (partial matching).
    """
    n = len(holes)
    sig: dict = {"hole_count": n}

    if n == 0:
        return sig

    centers = np.array([h["center"] for h in holes], dtype=float)
    centroid = centers.mean(axis=0)
    centered = centers - centroid

    if n == 1:
        sig["pairwise_norm"] = []
        sig["local_sorted"] = [[0.0]]
        sig["subsets"] = {}
        return sig

    # ── Pairwise distances ────────────────────────────────────────────────
    pairs = list(combinations(range(n), 2))
    pair_dists = np.array([np.linalg.norm(centered[i] - centered[j]) for i, j in pairs])
    max_dist = pair_dists.max()
    if max_dist < 1e-9:
        max_dist = 1.0

    norm_pair_dists = sorted((pair_dists / max_dist).tolist())
    sig["pairwise_norm"] = [round(d, 6) for d in norm_pair_dists]
    sig["scale_ref_mm"] = round(float(max_dist), 4)   # gerçek dünya ölçeği

    # ── Her deliğin komşu mesafeleri (sıralı) ────────────────────────────
    local_sorted = []
    for i in range(n):
        dists_from_i = sorted([
            round(float(np.linalg.norm(centered[i] - centered[j]) / max_dist), 6)
            for j in range(n) if j != i
        ])
        local_sorted.append(dists_from_i)
    # Satırları birbirine olan mesafeye göre sırala → rotation invariant
    local_sorted.sort()
    sig["local_sorted"] = local_sorted

    # ── Subset signatures (partial matching için) ─────────────────────────
    # k=2'den k=n-1'e kadar (en fazla k=6).
    # Her subset'te:
    #   indices            : hangi hole'lar seçildi
    #   pairwise_norm      : normalize mesafe imzası (rotation/scale-invariant)
    #   scale_ref_mm       : subset içindeki max pairwise mesafe (mm) → scaling
    #   hole_centers_local : centroid'e göre ortalanmış koordinatlar (mm)
    #                        RANSAC'ta estimateAffinePartial2D'ye doğrudan verilir
    subsets: dict = {}
    # n >= 10 (örn. 16 delikli parçalar): subset precompute yok.
    # Bu parçalar için RANSAC runtime'da random 2-nokta örneklemesi yapar.
    # Çünkü C(16,6)=8008 subset × her parça = JSON patlaması.
    # n < 10: k = 2..min(n-1, 6)
    if n >= 10:
        sig["subsets"] = {}
        sig["ransac_only"] = True   # matcher'a "subset kullanma, RANSAC uygula" sinyali
        return sig
    k_min = 2
    k_max = min(n - 1, 6)
    for k in range(k_min, k_max + 1):
        subset_list = []
        for combo in combinations(range(n), k):
            sub_centers = centered[list(combo)]          # (k, 2) — centroid'e göre

            sub_pairs = list(combinations(range(k), 2))
            sub_dists = [float(np.linalg.norm(sub_centers[a] - sub_centers[b]))
                         for a, b in sub_pairs]
            sub_max = max(sub_dists) if sub_dists else 1.0
            if sub_max < 1e-9:
                sub_max = 1.0

            # Sadece pairwise_norm sıralanır (imza için); koordinatlar orijinal sırada
            norm_sub = sorted([round(d / sub_max, 6) for d in sub_dists])

            subset_list.append({
                "indices":            list(combo),
                "pairwise_norm":      norm_sub,
                "scale_ref_mm":       round(float(sub_max), 4),
                "hole_centers_local": [[round(float(x), 4), round(float(y), 4)]
                                       for x, y in sub_centers],
            })
        subsets[str(k)] = subset_list
    sig["subsets"] = subsets

    return sig


# ─── Ana parse fonksiyonu ─────────────────────────────────────────────────────

def parse_dxf(dxf_path: str) -> list[dict]:
    """DXF dosyasını parse et → parça listesi döndür."""
    doc = ezdxf.readfile(dxf_path)
    msp = doc.modelspace()

    # INSERT'lerden ortak transform'u al (tüm parçalar aynı transform'u paylaşıyor)
    inserts = {ins.dxf.name: ins for ins in msp.query("INSERT")}

    pieces = []
    skipped = []

    for block_rec in doc.blocks:
        name = block_rec.name
        if not name.startswith("PCE_"):
            continue

        # ── Transform ────────────────────────────────────────────────────
        ins = inserts.get(name)
        if ins is None:
            skipped.append(name)
            continue
        scale  = float(ins.dxf.get("xscale", 1.0))
        rot    = float(ins.dxf.get("rotation", 0.0))   # derece
        offset = np.array([ins.dxf.insert.x, ins.dxf.insert.y], dtype=float)

        # Bu DXF'te rotation=0 ve tüm parçalar aynı offset → geometri block içinde
        # Not: rotation != 0 durumu için ilerleyen fazda affine transform eklenebilir

        # ── Holes ────────────────────────────────────────────────────────
        hole_entities = [e for e in block_rec
                         if e.dxftype() == "LWPOLYLINE" and e.dxf.layer == HOLE_LAYER]
        holes = [_hole_from_polyline(e, scale, offset) for e in hole_entities]

        # ── Outer contour ─────────────────────────────────────────────────
        contour = _outer_contour(block_rec, scale, offset)
        if contour is None:
            skipped.append(name)
            continue

        # ── Geometry ──────────────────────────────────────────────────────
        xmin, ymin = contour.min(axis=0)
        xmax, ymax = contour.max(axis=0)
        centroid = contour.mean(axis=0)

        # ── Hole signature ────────────────────────────────────────────────
        hole_sig = compute_hole_signature(holes)

        piece = {
            "piece_id":      name,
            "label":         _text_label(block_rec),
            "transform": {
                "scale":        scale,
                "rotation_deg": rot,
                "offset":       [round(float(offset[0]), 4), round(float(offset[1]), 4)],
            },
            "outer_contour": contour.round(4).tolist(),
            "holes":         holes,
            "centroid":      [round(float(centroid[0]), 4), round(float(centroid[1]), 4)],
            "bbox": {
                "xmin":   round(float(xmin), 4),
                "xmax":   round(float(xmax), 4),
                "ymin":   round(float(ymin), 4),
                "ymax":   round(float(ymax), 4),
                "width":  round(float(xmax - xmin), 4),
                "height": round(float(ymax - ymin), 4),
            },
            "hole_signature": hole_sig,
        }
        pieces.append(piece)

    pieces.sort(key=lambda p: p["piece_id"])

    # ── Neighborhood graph (ikinci geçiş) ─────────────────────────────────────
    _build_neighborhood(pieces, k=8)

    if skipped:
        print(f"[WARN] Skipped (no INSERT or no contour): {skipped}", file=sys.stderr)

    return pieces


# ─── Neighborhood Graph ───────────────────────────────────────────────────────

def _build_neighborhood(pieces: list[dict], k: int = 8) -> None:
    """
    Her parça için en yakın k komşuyu hesapla ve 'neighbors' alanına ekle.

    Her komşu kaydı:
      piece_id   : komşu parçanın ID'si
      dx, dy     : centroid farkı (mm) – ham, yönlü bilgi
      dist       : Öklid mesafesi (mm)
      angle_deg  : bu parçadan komşuya yön açısı (0°=sağ, CCW pozitif)

    neighborhood_signature (rotation-invariant):
      Komşular mesafeye göre sıralanır.
      Her komşu çifti arasındaki açı FARKI saklanır → rotation'dan bağımsız.
      norm_dists: komşu mesafeleri, en yakına normalize edilmiş.
    """
    centroids = {p["piece_id"]: np.array(p["centroid"]) for p in pieces}
    ids = list(centroids.keys())

    for piece in pieces:
        pid = piece["piece_id"]
        c0  = centroids[pid]

        # Tüm diğer parçalara mesafe + açı
        others = []
        for oid in ids:
            if oid == pid:
                continue
            c1 = centroids[oid]
            delta = c1 - c0
            dist  = float(np.linalg.norm(delta))
            angle = float(math.degrees(math.atan2(delta[1], delta[0])))
            others.append((dist, oid, float(delta[0]), float(delta[1]), angle))

        others.sort(key=lambda x: x[0])
        neighbors_raw = others[:k]

        neighbors = [
            {
                "piece_id":  oid,
                "dx":        round(dx, 4),
                "dy":        round(dy, 4),
                "dist":      round(dist, 4),
                "angle_deg": round(angle, 4),
            }
            for dist, oid, dx, dy, angle in neighbors_raw
        ]
        piece["neighbors"] = neighbors

        # ── Neighborhood signature (rotation-invariant) ───────────────────
        if len(neighbors_raw) < 2:
            piece["neighborhood_signature"] = {}
            continue

        dists  = np.array([r[0] for r in neighbors_raw])
        angles = np.array([r[4] for r in neighbors_raw])

        # Mesafeleri en yakına normalize et (scale-invariant değil ama
        # parça boyutuna göre görecelidir; scale biliniyorsa düzeltilir)
        norm_dists = (dists / dists[0]).tolist()

        # Pairwise açı farkları (rotation-invariant)
        # angle[j] - angle[i] for all i<j, wrapped to [-180, 180]
        angle_pairs = []
        n_nb = len(angles)
        for i in range(n_nb):
            for j in range(i + 1, n_nb):
                diff = float(angles[j] - angles[i])
                # [-180, 180] aralığına çek
                diff = (diff + 180) % 360 - 180
                angle_pairs.append(round(diff, 3))

        piece["neighborhood_signature"] = {
            "k":             len(neighbors),
            "norm_dists":    [round(d, 6) for d in norm_dists],
            "angle_pairs":   angle_pairs,   # rotation-invariant
            "neighbor_ids":  [n["piece_id"] for n in neighbors],
        }


# ─── İstatistik özeti ─────────────────────────────────────────────────────────

def print_summary(pieces: list[dict]) -> None:
    from collections import Counter
    print(f"\n{'='*55}")
    print(f"  Total pieces        : {len(pieces)}")
    hole_counts = Counter(p["hole_signature"]["hole_count"] for p in pieces)
    print(f"  Hole count distribution:")
    for cnt, freq in sorted(hole_counts.items()):
        print(f"    {cnt:3d} holes  -> {freq} pieces")

    xs = [p["bbox"]["xmin"] for p in pieces] + [p["bbox"]["xmax"] for p in pieces]
    ys = [p["bbox"]["ymin"] for p in pieces] + [p["bbox"]["ymax"] for p in pieces]
    print(f"  Canvas X range      : {min(xs):.1f} - {max(xs):.1f} mm")
    print(f"  Canvas Y range      : {min(ys):.1f} - {max(ys):.1f} mm")
    print(f"  Canvas width        : {max(xs)-min(xs):.1f} mm")
    print(f"  Canvas height       : {max(ys)-min(ys):.1f} mm")
    print(f"{'='*55}\n")


# ─── Görselleştirme ───────────────────────────────────────────────────────────

def visualize(pieces: list[dict]) -> None:
    """Tüm parçaları tek bir matplotlib canvas üzerinde göster."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("[WARN] matplotlib yüklü değil, görselleştirme atlandı.")
        return

    fig, ax = plt.subplots(figsize=(20, 8))
    colors = plt.cm.tab20.colors

    for i, p in enumerate(pieces):
        color = colors[i % len(colors)]
        contour = np.array(p["outer_contour"])
        closed = np.vstack([contour, contour[0]])
        ax.plot(closed[:, 0], closed[:, 1], color=color, linewidth=0.8)

        for h in p["holes"]:
            cx, cy = h["center"]
            r = h["radius"]
            circle = plt.Circle((cx, cy), r, color=color, fill=False, linewidth=0.8)
            ax.add_patch(circle)

        cx, cy = p["centroid"]
        ax.text(cx, cy, p["piece_id"].replace("PCE_", ""),
                fontsize=4, ha="center", va="center", color=color)

    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title(f"DXF Canvas – {len(pieces)} parça")
    ax.set_xlabel("X (mm)")
    ax.set_ylabel("Y (mm)")
    plt.tight_layout()
    plt.show()


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description="DXF kumaş parça parser")
    ap.add_argument("dxf", help="DXF dosya yolu")
    ap.add_argument("-o", "--output", default="pieces.json",
                    help="Çıktı JSON dosyası (varsayılan: pieces.json)")
    ap.add_argument("--vis", action="store_true",
                    help="Parçaları görselleştir")
    ap.add_argument("--no-contour", action="store_true",
                    help="JSON'a outer_contour noktalarını ekleme (dosya boyutunu küçültür)")
    args = ap.parse_args()

    print(f"[INFO] Parsing: {args.dxf}")
    pieces = parse_dxf(args.dxf)
    print_summary(pieces)

    if args.no_contour:
        for p in pieces:
            del p["outer_contour"]

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(pieces, f, ensure_ascii=False, indent=2)
    print(f"[INFO] Written -> {args.output}  ({len(pieces)} pieces)")

    if args.vis:
        if args.no_contour:
            print("[WARN] --no-contour ile --vis birlikte kullanılamaz.")
        else:
            # Contour'u yeniden parse et (output'tan sildik ise)
            visualize(pieces)


if __name__ == "__main__":
    main()
