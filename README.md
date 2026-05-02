# BovineVision-AI 🐄

BovineVision-AI is an autonomous, deep-learning-based computer vision pipeline designed for tracking, re-identifying, and analyzing the behavior of dairy cattle using standard overhead security cameras.

## 🚀 Features

*   **Hybrid Tracking System:** Combines strict spatial proximity tracking (bounding box geometry) with appearance-based metric learning (Siamese Networks).
*   **Siamese Re-Identification (Re-ID):** A Few-Shot learning model trained with Triplet Loss to accurately re-identify cows after heavy occlusion or leaving the camera frame.
*   **Auto-Enrollment & Continuous Learning:** The system automatically detects new, unrecognized cows and extracts their visual features when they are isolated. It continuously updates the gallery using Exponential Moving Average (EMA) to adapt to new lighting conditions and postures.
*   **Herd Size Limiter (Anti-Poisoning):** Prevents catastrophic data drift by locking the auto-enrollment mechanism once the expected herd capacity is reached. Novel or unrecognized poses are safely dumped into a human-in-the-loop review folder instead of corrupting the model.
*   **Behavior Analytics:** Classifies cattle behavior (`Feeding`, `Lying`, `Standing`) using a combination of Deep Learning Posture Classifiers (ResNet) and Geometric fallbacks against predefined Region of Interest (ROI) polygons.

## 📁 Architecture

*   `src/stage1_roi/`: Polygon masking logic to define Feeding Zones and Paddock boundaries.
*   `src/stage2_detection/`: YOLOv11 based object detection tailored for cattle detection.
*   `src/stage3_tracking/`: The core Tracker utilizing the Hungarian Matching Algorithm and Siamese feature embeddings.
*   `src/stage4_analytics/`: Temporal behavioral logging, geometric posture fallbacks, and statistical output generation.

## 🛠 Setup & Run

1.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
2.  **Prepare your environment:**
    Place your raw videos inside the `data/raw_videos/` directory.
3.  **Define ROI (Region of Interest):**
    Run the GUI tool to draw the feeding and paddock boundaries for your specific camera angle:
    ```bash
    python src/utils/label_gui.py
    ```
4.  **Run the Pipeline:**
    Execute the main pipeline to process videos and generate hourly behavioral statistics.
    ```bash
    python src/pipeline.py
    ```

## 📊 Analytics Output

The system generates hourly JSON logs detailing the exact seconds each cow spent feeding, lying, or standing. These logs are stored in `data/logs/` and are structured to be easily integrated into cloud dashboards or databases (e.g., Supabase) for long-term herd management.
