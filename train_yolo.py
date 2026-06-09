"""
=============================================================
  DISASTER RELIEF DRONE -- Phase 3: YOLOv8 Training
  Trains on VisDrone dataset for Person + Vehicle (Obstacle)
=============================================================

This script:
1. Loads the pretrained YOLOv8s (Small) weights.
2. Automates downloading and setting up the VisDrone dataset (via Ultralytics).
3. Configures training parameters optimized for the NVIDIA RTX 5060 (16GB VRAM) GPU.
4. Saves checkpoints and final weights in the runs/detect/disaster_drone folder.
"""

import os
from ultralytics import YOLO

def main():
    print("--- [Step 1] Initializing YOLOv8s Model ---")
    # Using yolov8s.pt (Small) for a great balance between speed and detection accuracy
    # of small objects (like people from aerial drone view)
    model = YOLO("yolov8s.pt")

    print("\n--- [Step 2] Starting Training on VisDrone Dataset ---")
    print("NOTE: On the first run, Ultralytics will auto-download the VisDrone dataset (~2.3 GB).")
    print("This might take a while depending on your internet connection.")
    print("Sit back, relax, and let it download & auto-extract!\n")

    # Training configuration optimized for RTX 5060 (16GB RAM / 8GB VRAM)
    results = model.train(
        data="VisDrone.yaml",    # Ultralytics built-in dataset specification (auto-downloads)
        epochs=100,              # Cap at 100 epochs (enough for decent transfer learning)
        imgsz=640,               # Default aerial inference image size
        batch=8,                 # Lowered from 16 to 8 to prevent thermal/power-spike laptop crashes
        device=0,                # Use NVIDIA GPU (RTX 5060 is device 0)
        patience=50,             # Early stopping if validation loss doesn't improve for 50 epochs
        save=True,               # Save model checkpoints
        save_period=10,          # Save checkpoint every 10 epochs
        cos_lr=True,             # Cosine learning rate scheduling for better convergence
        workers=0,               # Set to 0 on Windows to avoid shared memory / pagefile multiprocessing crash
        project="runs/detect",   # Output directory
        name="disaster_drone",   # Experiment name
    )

    print("\n=== Training Complete! ===")
    print("Best weights saved to: runs/detect/disaster_drone/weights/best.pt")
    print("Last checkpoint saved to: runs/detect/disaster_drone/weights/last.pt")

if __name__ == "__main__":
    main()
