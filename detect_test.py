"""
=============================================================
  DISASTER RELIEF DRONE -- Phase 3: YOLOv8 Inference Test
  Runs detection on Webcam, Video, or Image using best weights
=============================================================

Usage:
  1. Test on Webcam:
     & "C:\Users\Dell\AppData\Local\Programs\Python\Python310\python.exe" detect_test.py --source 0

  2. Test on Image:
     & "C:\Users\Dell\AppData\Local\Programs\Python\Python310\python.exe" detect_test.py --source path/to/image.jpg

  3. Test on Video:
     & "C:\Users\Dell\AppData\Local\Programs\Python\Python310\python.exe" detect_test.py --source path/to/video.mp4
"""

import argparse
import os
import sys
from ultralytics import YOLO

def main():
    parser = argparse.ArgumentParser(description="YOLOv8 Drone Detection Test Script")
    parser.add_argument(
        "--weights",
        type=str,
        default="runs/detect/disaster_drone/weights/best.pt",
        help="Path to trained YOLOv8 model weights (.pt)"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Inference source: '0' for webcam, or path to image/video file"
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for detections (0.0 to 1.0)"
    )
    args = parser.parse_args()

    # Fallback to pretrained model if best.pt doesn't exist yet
    weights_path = args.weights
    if not os.path.exists(weights_path):
        print(f"[WARN] Custom weights not found at: {weights_path}")
        print("Falling back to pretrained 'yolov8s.pt' for testing...")
        weights_path = "yolov8s.pt"

    print(f"\n--- [1/2] Loading YOLO model from {weights_path} ---")
    try:
        model = YOLO(weights_path)
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        sys.exit(1)

    # Determine source type
    source = args.source
    if source.isdigit():
        source = int(source)  # Convert to integer index for Webcam
        print(f"--- [2/2] Starting Live Webcam Inference (Device index: {source}) ---")
        print("Press 'q' or 'ESC' on the OpenCV window to exit.")
    else:
        print(f"--- [2/2] Running Inference on source: {source} ---")
        if not os.path.exists(source):
            print(f"❌ Error: Source path does not exist: {source}")
            sys.exit(1)

    # Run predictor
    # show=True opens an OpenCV window displaying the annotated stream/image in real-time
    model.predict(
        source=source,
        conf=args.conf,
        show=True,
        save=True,
        device=0  # Run on GPU
    )

    print("\n🎉 Inference complete! Outputs saved in runs/detect/predict/")

if __name__ == "__main__":
    main()
