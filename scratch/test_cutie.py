import cv2
import torch
import numpy as np
from ultralytics import YOLO
from src.stage3_tracking.cutie_tracker import CutieTracker

def test():
    print("Loading YOLO...")
    # Load YOLO
    yolo = YOLO("yolo11m-seg.pt")
    
    # Read image
    img = cv2.imread("assets/cam1_reference.jpg") # Or any other image
    if img is None:
        print("Image not found. Exiting.")
        return
        
    print("Running YOLO...")
    results = yolo(img, classes=[19], conf=0.45) # 19 is cow
    
    if not results or len(results[0].boxes) == 0:
        print("No cows found by YOLO.")
        return
        
    res = results[0]
    masks = res.masks
    
    detections = []
    for i, box in enumerate(res.boxes):
        coords = box.xyxy[0].cpu().numpy().astype(int)
        x1, y1, x2, y2 = coords
        
        mask_img = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
        if masks is not None and len(masks.xy) > i:
            poly = masks.xy[i]
            if len(poly) > 0:
                cv2.fillPoly(mask_img, [np.int32(poly)], 1)
                
        detections.append({
            "id": i + 1,
            "bbox": [x1, y1, x2, y2],
            "mask": mask_img
        })
        
    print(f"Found {len(detections)} cows.")
    for d in detections:
        print(f"Mask {d['id']} sum: {np.sum(d['mask'])}")
        
    print("Initializing Cutie...")
    cutie = CutieTracker()
    success = cutie.initialize(img, detections)
    print(f"Cutie initialized: {success}")
    
    print("Tracking next frame...")
    # Just pass the same image to see if it tracks
    tracked = cutie.track(img)
    print(f"Tracked {len(tracked)} objects.")
    for t in tracked:
        print(f"Tracked ID {t['id']} bbox: {t['bbox']} mask_sum: {np.sum(t['mask'])}")

if __name__ == "__main__":
    test()
