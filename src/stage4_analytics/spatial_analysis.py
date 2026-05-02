"""
BovineVision-AI — Stage 4: Spatial Analysis

İneklerin ROI içindeki konumlarına göre davranışlarını (Yem yiyor vb.) analiz eder.
"""

from src.stage1_roi.masking import point_in_roi_cached

def analyze_behavior(det: dict, roi_config: dict, is_lying: bool) -> str:
    """
    İneğin mevcut tespit verisine göre ne yaptığını ("feeding", "lying", "standing") döner.
    V2.0 Geometrik Postür Mantığı:
    1. Yatma: Postür modeli 'is_lying' = True diyorsa yatıyordur.
    2. Yem Yeme: İnek Feeding_ROI içindeyse VE iskelet analizinde kafası aşağıdaysa (Head-down) -> feeding
    3. Dikilme: Feeding_ROI içindeyse ama kafası yukarıdaysa -> standing
    """
    centroid = det["centroid"]
    kpts = det.get("keypoints", None)
    aspect_ratio = det.get("aspect_ratio", 1.0)
    
    # Kural 1: Yatma (Model VEYA Geometrik)
    # Postür modeli True diyorsa VEYA kutu aşırı yataysa (İnek yan dönmüş yatıyordur)
    if is_lying or aspect_ratio > 1.8:
        return "lying"
        
    # Kural 2: Yem Yeme (Geometrik Head-Down Analizi)
    in_feeding_zone = point_in_roi_cached(centroid, "Feeding_ROI", roi_config)
    
    if in_feeding_zone:
        is_head_down = False
        
        # Eğer YOLO-Pose keypointleri geldiyse iskelet açısına bak
        if kpts is not None and len(kpts) > 6:
            nose = kpts[0]  # [x, y]
            l_shoulder = kpts[5]
            r_shoulder = kpts[6]
            
            shoulder_y = (l_shoulder[1] + r_shoulder[1]) / 2.0
            nose_y = nose[1]
            
            bbox_h = det["bbox"][3] - det["bbox"][1]
            if bbox_h > 0:
                if nose_y > shoulder_y + (bbox_h * 0.1):
                    is_head_down = True
                    
        # Keypoint yoksa (Kutu modelindeysek) en/boy oranına bak
        else:
            # İnek yemliğe kafasını soktuğunda kameraya arkasını döner (Genişlik azalır, Yükseklik artar -> Oran < 1.0)
            # Eğer sağa sola bakıyorsa gövdesi yan döneceği için oran büyür (> 1.2)
            if aspect_ratio <= 1.15: 
                is_head_down = True
                
        if is_head_down:
            return "feeding"
        else:
            return "standing"
            
    # Geriye kalan her şey: Ayakta dikiliyor veya geziniyor
    return "standing"
