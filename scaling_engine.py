import math
import itertools

def get_pairwise_distances(holes):
    """
    Verilen (x, y) delik listesinin kendi içindeki tüm kombinasyonları için 
    uzaklıkları hesaplar ve azdan çoğa doğru sıralanmış bir liste döndürür.
    """
    distances = []
    # itertools.combinations ile tüm ikili delik çiftlerini (A-B, A-C, B-C vb.) buluyoruz
    for h1, h2 in itertools.combinations(holes, 2):
        # Pisagor teoremi (Euclidean Distance)
        dist = math.dist(h1, h2)
        distances.append(dist)
    
    return sorted(distances)

def calculate_scale_from_holes(pixel_holes, dxf_holes):
    """
    Yöntem 1'i (Delikler Arası Mesafe) kullanarak Piksel -> Milimetre (mm_per_px) değerini hesaplar.
    
    Parametreler:
        pixel_holes: Görüntü işlemeyle fotoğraftan tespit edilen delikler. Format: [(cx, cy), ...]
        dxf_holes: Eşleşen DXF kalıp bilgisinden çekilmiş delikler. Format: [(X, Y), ...]
        
    Dönüş Değeri:
        float: 1 pikselin milimetre cinsinden değeri (Ölçek çarpanı)
    """
    if len(pixel_holes) < 2 or len(dxf_holes) < 2:
        raise ValueError("Kritik Hata: Yöntem 1 (Mesafe) ile scaling yapabilmek için fotoğrafta ve kalıpta en az 2 delik olmalıdır.")
        
    # Her iki dünyadaki tüm olası delik mesafelerini hesaplıyoruz
    pixel_distances = get_pairwise_distances(pixel_holes)
    dxf_distances = get_pairwise_distances(dxf_holes)
    
    # Çoklu delik senaryosunda eşleşme kaymalarından korunmak için
    # her iki gruptaki "En Uzak İki Deliği" (listenin son elemanı) referans almak en güvenli yöntemdir.
    # Çünkü mesafe büyüdükçe piksellerden kaynaklı 1-2 piksellik kayma hatalarının (noise) genel orana etkisi azalır.
    max_pixel_dist = pixel_distances[-1]
    max_dxf_dist = dxf_distances[-1]
    
    if max_pixel_dist == 0:
         raise ValueError("Hatalı Veri: Pikseller arası en uzak mesafe 0 çıktı, pikseller üst üste tespit edilmiş olabilir.")
         
    # Sihirli katsayıyı hesaplıyoruz: Gerçek Uzunluk / Piksel Uzunluğu
    mm_per_px = max_dxf_dist / max_pixel_dist
    
    return mm_per_px

# Script doğrudan çalıştırılırsa bir simülasyon test yapalım:
if __name__ == "__main__":
    print("-" * 40)
    print("SCALING - YÖNTEM 1 TEST SİMÜLASYONU")
    print("-" * 40)
    
    # Analyzer kodunun fotoğraftan bulduğu farazi iki delik (Piksel cinsinden)
    mock_pixel_holes = [(160.0, 200.0), (460.0, 600.0)]
    
    # Gerçek DXF kalıbında yer alan aynı iki deliğin orijinale göre pozisyonları (Milimetre cinsinden)
    mock_dxf_holes = [(0.0, 0.0), (150.0, 200.0)]
    
    # 1. Fotoğraftaki pikseller arası mesafe (Pisagor): sqrt((460-160)^2 + (600-200)^2) = sqrt(300^2 + 400^2) = 500 px.
    # 2. Kalıptaki gerçek mm mesafe (Pisagor): sqrt((150-0)^2 + (200-0)^2) = sqrt(150^2 + 200^2) = 250 mm.
    # 3. Beklenen sonuç: 250 / 500 = 0.5 mm/pixel çıkmalı.
    
    try:
        scale = calculate_scale_from_holes(mock_pixel_holes, mock_dxf_holes)
        print(f"Fotoğraftaki tespit edilen delik sayısı: {len(mock_pixel_holes)}")
        print(f"Kalıptaki referans delik sayısı: {len(mock_dxf_holes)}")
        print(f"\n=> SONUÇ: Bulunan Ölçek Çarpanı! 1 piksel = {scale:.4f} mm'dir.")
        print("=> Fotoğraftaki herhangi bir X piksel değerini gerçek dünyada mm yapmak için bu sayıyla çarp.")
    except Exception as e:
        print(f"Pürüz çıktı: {e}")
