import json
import math
import itertools
import numpy as np

def get_centers(polylines):
    """DXF içindeki layer 11 çokgenlerinin merkezlerini hesaplar."""
    centers = []
    for poly in polylines:
        cx = sum(p[0] for p in poly) / len(poly)
        cy = sum(p[1] for p in poly) / len(poly)
        centers.append((cx, cy))
    return centers

def get_distance_signature(points):
    """
    Verilen koordinat kümesinin kendi içindeki tüm uzaklık 
    kombinasyonlarını sıralı bir dizi (imza) olarak döndürür.
    """
    distances = []
    for p1, p2 in itertools.combinations(points, 2):
        distances.append(math.dist(p1, p2))
    return np.array(sorted(distances))

class ConstellationMatcher:
    def __init__(self, json_path="canvas_data.json"):
        with open(json_path, "r", encoding='utf-8') as f:
            self.data = json.load(f)
            
        self.library = {}
        # Kütüphaneyi parça ismi -> delik koordinatları şeklinde indeksle
        for piece_name, piece in self.data["blocks"].items():
            holes_polys = piece.get("holes", [])
            centers = get_centers(holes_polys)
            if len(centers) >= 2:
                self.library[piece_name] = centers
                
    def identify_piece(self, detected_holes_mm, tolerance=10.0):
        """
        Kameradan gelen delikleri DXF kütüphanesinde arar.
        [YENİ] Detekte edilen delikler arasında gürültü (fazladan delik) olsa bile çalışır.
        [YENİ] Kısmi eşleşme (Partial Matching) algoritması geliştirildi.
        """
        N_det = len(detected_holes_mm)
        if N_det < 2:
            return {"error": "Eşleştirme için en az 2 delik gereklidir."}
            
        # Kameradan gelen noktaların kendi içindeki tüm mesafeler
        det_signature = get_distance_signature(detected_holes_mm)
        
        best_match = None
        best_score = 0.0 # Kaç delik eşleşiyor?
        
        for piece_name, template_holes in self.library.items():
            M_tpl = len(template_holes)
            
            # Kütüphane imzası
            tpl_signature = get_distance_signature(template_holes)
            
            # [STRATEJİ] İmzaların içindeki benzer mesafeleri bulalım.
            # Eğer tpl_signature'daki çoğu mesafe det_signature'da varsa, bu parça adaydır.
            matches = 0
            for d_tpl in tpl_signature:
                # det_signature içinde bu mesafeye yakın olan var mı?
                # det_signature sıralı olduğu için hızlıca d_tpl-tol ve d_tpl+tol arasına bakılabilir
                diffs = np.abs(det_signature - d_tpl)
                if np.min(diffs) < tolerance:
                    matches += 1
            
            # Eşleşme oranına göre skorla (En az %50 veya en az 3 delik eşleşmesi gibi)
            score = matches / len(tpl_signature) if len(tpl_signature) > 0 else 0
            
            # Eğer parça çok delikli ise (örn 7 delik = 21 edge), 
            # eşleşen kenar sayısı (matches) bize güçlü bir sinyal verir.
            if matches > 1 and score > 0.4:
                # Bu parça kuvvetli bir adaydır.
                # En çok isabet alan (matches) ve yoğunluğu yüksek olanı seç.
                # Ağırlıklı bir puanlama kullanalım:
                final_rank = matches * score 
                
                if final_rank > (best_match["rank"] if best_match else -1):
                    best_match = {
                        "piece_name": piece_name,
                        "rank": final_rank,
                        "matches_count": matches,
                        "score": score
                    }
        
        if best_match:
            # Emin olmak için en iyi skoru geri döndür
            return best_match
        else:
            return {"error": "Hiçbir parça geometrik imzaya uymadı."}
        
        if best_match:
            return best_match
        else:
            return {"error": f"Tolerans sınırları ({tolerance}mm) içerisinde hiçbir kalıpla eşleşmedi."}

# Test Kodu (Doğrudan konsoldan simülasyon)
if __name__ == "__main__":
    print("-" * 50)
    print("CONSTELLATION (TAKIMYILDIZI) KISMİ EŞLEŞTİRME TESTİ")
    print("-" * 50)
    
    # 1. DXF hafızasını belleğe yükle
    matcher = ConstellationMatcher("canvas_data.json")
    print(f"[BİLGİ] Kütüphaneye {len(matcher.library)} adet uygun kalıp parçası yüklendi.\n")
    
    # 2. BİR KAMERA VAKASI SİMÜLE EDELİM:
    # Farz edelim banttan darmadağın halde bir PCE_043 parçası geçiyor.
    # Bu aslan parçasının kalıbında aslında 7 deliği var. 
    # Fakat kameramız kumaş katlandığı için sadece ilk 3 deliğini görebildi!
    true_piece_holes = matcher.library.get("PCE_043")
    
    if true_piece_holes and len(true_piece_holes) >= 3:
        # Deliklere sahte rotasyon (açı) ve noise (kayma) ekliyoruz (Kamera optiğimizi simüle ediyoruz)
        angle = math.radians(65) # Kumaş 65 derece çarpık duruyor
        cos_A, sin_A = math.cos(angle), math.sin(angle)
        
        fake_camera_detection_mm = []
        # İlk 3 deliği alıyoruz (4 deliği tamamen kayıp)
        for x, y in true_piece_holes[:3]: 
            # Kumaşı 65 derece Döndür, rastgele bir eksene kaydır(ötele) ve merkeze 1-2 mm gürültü hatası karıştır.
            rx = x * cos_A - y * sin_A + 1200.0 + np.random.uniform(-1.5, 1.5)
            ry = x * sin_A + y * cos_A - 800.0 + np.random.uniform(-1.5, 1.5)
            fake_camera_detection_mm.append((rx, ry))
            
        print("[SENARYO] Banttan bir kumaş geçiyor.")
        print("          - Fotoğraf çekildi, Analyzer kodun içinde SADECE 3 delik buldu.")
        print("          - Parça 65 derece döndürülmüş ve ufak optik hata içeriyor.")
        print("          - Aslında parça PCE_043 ama sistem henüz bilmiyor. Arama yapılıyor...")
        
        # 3. YAZDIĞIMIZ YAPAY ZEKA ÇALIŞIYOR (Bu kumaş kim?)
        result = matcher.identify_piece(fake_camera_detection_mm, tolerance=10.0)
        
        print("\n[SİSTEM SONUCU]")
        if "piece_name" in result:
            print(f"> BULDUM! Bu devasa karışık banttaki parça:  {result['piece_name']}")
            print(f"> Eşleşen kenar sayısı: {result['matches_count']}")
            print(f"> Güven skoru: {result['score']:.2f}")
        else:
            print(f"> Hata: {result['error']}")
