import cv2
import numpy as np
import math
import itertools

class PoseEstimator:
    def __init__(self):
        pass

    def calculate_pose(self, camera_points, template_points, ransac_trials=1000, inlier_threshold=15.0):
        """
        [YENİ] RANSAC Tabanlı Hızlı Hizalama.
        Eski permütasyon yönteminin aksine, rastgele örnekleme ile binlerce delik arasında 
        milisaniyeler içinde en iyi eşleşmeyi bulur.
        """
        N = len(camera_points)
        M = len(template_points)
        
        if N < 2 or M < 2:
            return {"error": "Poz hizalaması için en az 2 delik noktası gereklidir."}
            
        cam_pts = np.array(camera_points, dtype=np.float32)
        tpl_pts = np.array(template_points, dtype=np.float32)
        
        best_transform = None
        best_inliers = -1
        best_mse = float('inf')
        
        # [STRATEJİ] RANSAC: Rastgele 2 template noktası seç, tüm kamera çiftlerine bak (veya tam tersi)
        for _ in range(ransac_trials):
            # Rastgele 2 nokta seç (Kalıptan)
            tpl_idx = np.random.choice(M, 2, replace=False)
            src_pair = tpl_pts[tpl_idx]
            
            # Rastgele 2 nokta seç (Kameradan)
            cam_idx = np.random.choice(N, 2, replace=False)
            dst_pair = cam_pts[cam_idx]
            
            # Affine Partial transform (Scale, Rotation, Translation)
            T, _ = cv2.estimateAffinePartial2D(src_pair, dst_pair)
            
            if T is not None:
                # Tüm kalıp noktalarını bu matrisle dönüştür
                transformed_tpl = cv2.transform(np.array([tpl_pts]), T)[0]
                
                # Her bir kalıp noktası için en yakın kamera noktasını bul
                inliers = 0
                total_error = 0
                for pt in transformed_tpl:
                    dists = np.linalg.norm(cam_pts - pt, axis=1)
                    min_dist = np.min(dists)
                    if min_dist < inlier_threshold:
                        inliers += 1
                        total_error += min_dist**2
                
                # Başarı kriteri: En çok inlier (nokta örtüşmesi) ve en düşük hata
                if inliers > best_inliers or (inliers == best_inliers and total_error < best_mse):
                    best_inliers = inliers
                    best_mse = total_error / max(1, inliers)
                    best_transform = T

        if best_transform is None or best_inliers < 2:
            return {"error": "Hizalama işlemi için tutarlı bir transformasyon bulunamadı."}
            
        # Sonuçları ayrıştır
        a = best_transform[0, 0]
        b = best_transform[1, 0]
        angle = math.degrees(math.atan2(b, a))
        tx, ty = best_transform[0, 2], best_transform[1, 2]
        
        return {
            "rotation_degrees": angle,
            "translation_x": tx,
            "translation_y": ty,
            "inlier_count": best_inliers,
            "mse_error": best_mse,
            "affine_matrix": best_transform.tolist()
        }

if __name__ == "__main__":
    print("-" * 55)
    print("POSE ESTIMATION (HIZALAMA & ROKET MATRİSİ) TESTİ")
    print("-" * 55)
    
    # 1. Kütüphanedeki gerçek şablon delikleri
    template_holes = [(0.0, 0.0), (100.0, 0.0), (50.0, 80.0)]
    
    # 2. VAKA SİMÜLASYONU: Kumaş banttan ters açıyla, uzağa düşmüş şekilde geliyor
    # Gerçek durumu biz biliyoruz: -62.5 derece dönmüş. X'te 415, Y'de 880 kaymış.
    true_angle = -62.5
    angle_rad = math.radians(true_angle)
    tx, ty = 415.0, 880.0
    
    # Bu formülü kumaşa uygulayıp yapay bir kamera görüntüsü oluşturuyoruz
    camera_holes = []
    for x, y in template_holes:
        rx = x * math.cos(angle_rad) - y * math.sin(angle_rad) + tx
        ry = x * math.sin(angle_rad) + y * math.cos(angle_rad) + ty
        camera_holes.append((rx, ry))
        
    print(f"[Şu anki gerçek durum] Kumaş -62.5 derece döndüldü ve X:415, Y:880 ötelendi.")
    
    # İşleri zorlaştıralım: Kameranın delikleri bulma Sırasi (H1,H0,H2) karışmış olsun (Kamera hangi delik hangisi bilmez)
    camera_holes_shuffled = [camera_holes[1], camera_holes[2], camera_holes[0]]
    
    # 3. YAZILIMIMIZ DEVREYE GİRİYOR
    print("[YZ ALGORİTMASI ÇALIŞIYOR] Yapboz birleştiriliyor...")
    estimator = PoseEstimator()
    result = estimator.calculate_pose(camera_holes_shuffled, template_holes)
    
    if "error" not in result:
        print("\n>>> ALGORİTMANIN ROBOTA GÖNDERECEĞİ GİZLİ VERİLER ÇÖZÜLDÜ <<<")
        print(f"Parçanın Tespit Edilen Dönme Açısı : {result['rotation_degrees']:.2f} Derece")
        print(f"Tespit Edilen X Kayması            : {result['translation_x']:.2f} mm")
        print(f"Tespit Edilen Y Kayması            : {result['translation_y']:.2f} mm")
        print(f"Eşleşen Nokta Sayısı (Inliers)     : {result['inlier_count']}")
        print(f"Hizalama Başarı Uyum Hatası (MSE)  : {result['mse_error']:.5f}")
    else:
        print(result["error"])
