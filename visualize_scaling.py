import json
import matplotlib.pyplot as plt
import numpy as np
import math
import itertools

# --- SCALING KODUMUZ ---
def get_pairwise_distances(holes):
    distances = []
    for h1, h2 in itertools.combinations(holes, 2):
        dist = math.dist(h1, h2)
        distances.append(dist)
    return sorted(distances)

def calculate_scale_from_holes(pixel_holes, dxf_holes):
    if len(pixel_holes) < 2 or len(dxf_holes) < 2:
        return 1.0
    pixel_distances = get_pairwise_distances(pixel_holes)
    dxf_distances = get_pairwise_distances(dxf_holes)
    return dxf_distances[-1] / pixel_distances[-1]

# --- SCRIPT ---
def get_centers(polylines):
    centers = []
    for poly in polylines:
        pts = np.array(poly)
        cx = np.mean(pts[:, 0])
        cy = np.mean(pts[:, 1])
        centers.append((cx, cy))
    return centers

# 1. DXF verisini oku
with open("canvas_data.json", "r", encoding='utf-8') as f:
    data = json.load(f)

# Birden fazla delik olan bir parca bulalim
target_piece = None
dxf_contours = None
dxf_holes_mm = []

for name, piece in data["blocks"].items():
    if len(piece["holes"]) >= 2:
        target_piece = name
        # Dis hatlar (Sadece gorsel icin)
        dxf_contours = piece["contours"][0]
        # Gerçek mm cinsinden 2 adet delik merkezi
        dxf_holes_mm = get_centers(piece["holes"])
        break

dxf_contour_pts = np.array(dxf_contours)
dxf_holes_pts = np.array(dxf_holes_mm)

# 2. Kamera Cekimini Simule Et (Scale + Rotation + Translation)
true_scale = 0.42 # 1 pixel = 0.42 mm (Yani pixels = mm / 0.42)
angle = math.radians(35) # 35 derece donmus
tx, ty = 1200, 800 # Kamerada yana kaymis

def transform_to_pixels(pts):
    # Scale'i tersine cevir
    pts_px = pts / true_scale
    # Dondur
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    rot_matrix = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
    pts_px = np.dot(pts_px, rot_matrix)
    # Otele
    pts_px[:, 0] += tx
    pts_px[:, 1] += ty
    return pts_px

pixel_contour = transform_to_pixels(dxf_contour_pts)
pixel_holes_px = transform_to_pixels(dxf_holes_pts).tolist()
pixel_holes_px = [(x, y) for x, y in pixel_holes_px]

# 3. YAZILIMIMIZ DEVREYE GİRSİN: Scaling'i Hesapla
calculated_scale = calculate_scale_from_holes(pixel_holes_px, dxf_holes_mm)

# Piksellerden tekrar mm'ye hizli donusum cizimi icin:
# Sadece scale'i uygula boyutu mm yap (Hizalama -Registration- asamasini ayrica simule etmiyoruz, sadece olcegi cizecegiz)
scaled_contour_back = pixel_contour * calculated_scale
scaled_holes_back = np.array(pixel_holes_px) * calculated_scale

# 4. GORSELLİK (Matplotlib)
fig, axs = plt.subplots(1, 3, figsize=(18, 6))

# A. Ham Kameradan Gelen Data (Piksel Dünyası)
axs[0].plot(pixel_contour[:, 0], pixel_contour[:, 1], 'b-', label="Dış Hat")
ph_pts = np.array(pixel_holes_px)
axs[0].scatter(ph_pts[:, 0], ph_pts[:, 1], c='r', s=100, label="Tespit: Delikler")
axs[0].set_title("Kamera Görüntüsü\n(Piksel - Devasa ve Kaymış)", fontsize=14)
axs[0].invert_yaxis()
axs[0].set_xlabel("X (Piksel)")
axs[0].set_ylabel("Y (Piksel)")
axs[0].grid(True, linestyle='--', alpha=0.6)
axs[0].legend()

# B. Sadece Ölçekleme Yaptıktan Sonraki Hali (MM'ye Dönüştü)
axs[1].plot(scaled_contour_back[:, 0], scaled_contour_back[:, 1], 'g-', label="Matematiksel Küçültme")
axs[1].scatter(scaled_holes_back[:, 0], scaled_holes_back[:, 1], c='r', s=100)
axs[1].set_title(f"Scala İle Küçülttük\n(1 Piksel = {calculated_scale:.4f} mm)", fontsize=14)
axs[1].invert_yaxis()
axs[1].set_xlabel("X (Milimetre)")
axs[1].set_ylabel("Y (Milimetre)")
axs[1].grid(True, linestyle='--', alpha=0.6)
axs[1].legend()

# C. Gerçek DXF Kalıp Referansı
axs[2].plot(dxf_contour_pts[:, 0], dxf_contour_pts[:, 1], 'k-', label="Orijinal DXF Kalıp", linewidth=2)
axs[2].scatter(dxf_holes_pts[:, 0], dxf_holes_pts[:, 1], c='r', s=100)
axs[2].set_title(f"Hedef: DXF Referansı\n({target_piece})", fontsize=14)
axs[2].invert_yaxis()
axs[2].set_xlabel("X (Milimetre)")
axs[2].set_ylabel("Y (Milimetre)")
axs[2].grid(True, linestyle='--', alpha=0.6)
axs[2].legend()

plt.tight_layout()
plt.savefig("scaling_gorsel_kanit.png", dpi=150)
print(f"Görsel kanıt oluşturuldu: scaling_gorsel_kanit.png")
