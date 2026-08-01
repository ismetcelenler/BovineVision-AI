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
    if is_lying or aspect_ratio > 1.8:
        return "lying"
        
    # Kural 2: Yem Yeme (Tripwire veya Çokgen)
    is_head_down = False
    assigned_slot = None
    
    if "tripwire" in roi_config and "slots" in roi_config:
        # --- IPdome02 (Ön Kamera) Mantığı ---
        p1, p2 = roi_config["tripwire"]
        cx, cy = centroid
        x1, y1, x2, y2 = det["bbox"] # y2 kutunun en altı (kameraya en yakın yeri)
        
        # X noktasına göre Tripwire'ın Y değerini bul (Doğru denklemi)
        # y - y1 = m * (x - x1)
        if p2[0] - p1[0] != 0:
            m = (p2[1] - p1[1]) / (p2[0] - p1[0])
            line_y = p1[1] + m * (cx - p1[0])
        else:
            line_y = p1[1] # Dikey çizgi (teorik olarak imkansız yemlik için)
            
        # Kutunun en alt kısmı (y2) veya merkezi (cy) çizgiyi geçtiyse (Kamerada aşağı indikçe Y artar)
        # İneğin burnu çizginin "altına" indiyse yiyordur.
        if y2 > line_y:
            is_head_down = True
            
            # Hangi Slotta yediğini bul (X eksenine göre en yakın slot)
            min_dist = float('inf')
            for i, slot_pt in enumerate(roi_config["slots"]):
                dist = abs(cx - slot_pt[0])
                if dist < min_dist:
                    min_dist = dist
                    assigned_slot = i + 1
                    
            det["current_slot"] = assigned_slot # Det'in içine yazalım ki sonradan okunabilsin
            
        if is_head_down:
            return "feeding"
            
    else:
        # --- Dam-1 (Eski Kamera) Mantığı ---
        in_feeding_zone = point_in_roi_cached(centroid, "Feeding_ROI", roi_config)
        if in_feeding_zone:
            if kpts is not None and len(kpts) > 6:
                nose = kpts[0]
                l_shoulder = kpts[5]
                r_shoulder = kpts[6]
                shoulder_y = (l_shoulder[1] + r_shoulder[1]) / 2.0
                nose_y = nose[1]
                bbox_h = det["bbox"][3] - det["bbox"][1]
                if bbox_h > 0:
                    if nose_y > shoulder_y + (bbox_h * 0.1):
                        is_head_down = True
            else:
                if aspect_ratio <= 1.15: 
                    is_head_down = True
                    
            if is_head_down:
                return "feeding"
                
    # Geriye kalan her şey
    return "standing"
