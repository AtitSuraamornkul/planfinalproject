#!/usr/bin/env python3
"""
Comprehensive Benchmark: SSD MobileNetV2 + YOLOv8 (n,s,m,l,x) with all BoxMOT trackers and ReID models
Outputs MOT format files organized by detector name.
"""
import cv2
import torch
import argparse
import numpy as np
import ssl
import time
from pathlib import Path

# Disable SSL verification for model downloads
ssl._create_default_https_context = ssl._create_unverified_context

# BoxMOT trackers
from boxmot import BoostTrack, OcSort, StrongSort, HybridSort, DeepOcSort, ByteTrack, BotSort

# ----------------------------
# Configuration
# ----------------------------
DETECTORS = [
    "ssd_mobilenetv2",
    "yolov8n",
    "yolov8s", 
    "yolov8m",
    "yolov8l",
    "yolov8x"
]

TRACKERS = [
    "ocsort",
    "bytetrack",
    "botsort",
    "deepocsort",
    "strongsort",
    "boosttrack",
    "hybridsort"
]

REID_MODELS = [
    "osnet_x0_25_msmt17.pt",
    "osnet_x1_0_msmt17.pt",
    "osnet_x0_25_market1501.pt",
    "lmbn_n_cuhk03_d.pt",
    "clip_market1501.pt"
]

# SSD paths
SSD_MODEL_PATH = "ssd_mobilenet_v2_coco_2018_03_29/frozen_inference_graph.pb"
SSD_CONFIG_PATH = "ssd_mobilenet_v2_coco.pbtxt"

# ----------------------------
# Argument parser
# ----------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Comprehensive detector/tracker/ReID benchmark")
    parser.add_argument("--source", type=str, default="videos/test_video1.MP4",
                        help="Input video file")
    parser.add_argument("--output-dir", type=str, default="benchmark_results",
                        help="Output directory for results")
    parser.add_argument("--conf", type=float, default=0.3,
                        help="Detection confidence threshold")
    parser.add_argument("--detectors", type=str, nargs="+", default=None,
                        help="Specific detectors to run (default: all)")
    parser.add_argument("--trackers", type=str, nargs="+", default=None,
                        help="Specific trackers to run (default: all)")
    parser.add_argument("--reid-models", type=str, nargs="+", default=None,
                        help="Specific ReID models to run (default: all)")
    return parser.parse_args()

# ----------------------------
# SSD MobileNetV2 Detector
# ----------------------------
class SSDDetector:
    def __init__(self, model_path=SSD_MODEL_PATH, config_path=SSD_CONFIG_PATH):
        print(f"  Loading SSD MobileNetV2...")
        self.net = cv2.dnn.readNetFromTensorflow(model_path, config_path)
        self.name = "ssd_mobilenetv2"
    
    def detect(self, frame, conf_threshold=0.3):
        (h, w) = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, size=(300, 300), swapRB=True, crop=False)
        self.net.setInput(blob)
        detections = self.net.forward()
        
        results = []
        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > conf_threshold:
                class_id = int(detections[0, 0, i, 1])
                if class_id == 1:  # Person
                    box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                    (x1, y1, x2, y2) = box.astype("int")
                    if x2 > x1 and y2 > y1:
                        results.append([x1, y1, x2, y2, confidence, 0])
        
        return np.array(results) if results else np.empty((0, 6))

# ----------------------------
# YOLOv8 Detector
# ----------------------------
class YOLOv8Detector:
    def __init__(self, model_size="n"):
        from ultralytics import YOLO
        model_name = f"yolov8{model_size}.pt"
        print(f"  Loading YOLOv8{model_size}...")
        self.model = YOLO(model_name)
        self.name = f"yolov8{model_size}"
        self.model_size = model_size
    
    def detect(self, frame, conf_threshold=0.3):
        results = self.model(frame, conf=conf_threshold, classes=[0], verbose=False)  # class 0 = person
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = box.conf[0].cpu().numpy()
                    cls = box.cls[0].cpu().numpy()
                    detections.append([x1, y1, x2, y2, conf, cls])
        
        return np.array(detections) if detections else np.empty((0, 6))

# ----------------------------
# Tracker Factory
# ----------------------------
def create_tracker(method, reid_weights, device):
    tracker_map = {
        "boosttrack": BoostTrack,
        "ocsort": OcSort,
        "deepocsort": DeepOcSort,
        "strongsort": StrongSort,
        "hybridsort": HybridSort,
        "bytetrack": ByteTrack,
        "botsort": BotSort
    }
    
    TrackerClass = tracker_map.get(method)
    if TrackerClass is None:
        raise ValueError(f"Unknown tracker: {method}")
    
    return TrackerClass(reid_weights=reid_weights, device=device, half=False)

# ----------------------------
# Process video with a specific configuration
# ----------------------------
def process_video(video_path, detector, tracker, output_file, conf_threshold=0.3):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"    ERROR: Cannot open video {video_path}")
        return False
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    with open(output_file, "w") as f:
        frame_num = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_num += 1
            
            # Detect
            detections = detector.detect(frame, conf_threshold)
            
            # Track
            tracks = tracker.update(detections, frame)
            
            # Write MOT format
            for det in tracks:
                x1, y1, x2, y2, track_id, conf, cls, *_ = det
                w = x2 - x1
                h = y2 - y1
                f.write(f"{frame_num},{int(track_id)},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},{conf:.2f},-1,-1,-1\n")
    
    cap.release()
    return True

# ----------------------------
# Main
# ----------------------------
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Validate video
    video_path = Path(args.source)
    if not video_path.exists():
        print(f"ERROR: Video not found: {video_path}")
        return
    
    # Get video info
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    
    print(f"\nVideo: {video_path}")
    print(f"  Resolution: {width}x{height}, FPS: {fps}, Frames: {total_frames}")
    
    # Determine what to run
    detectors_to_run = args.detectors if args.detectors else DETECTORS
    trackers_to_run = args.trackers if args.trackers else TRACKERS
    reid_models_to_run = args.reid_models if args.reid_models else REID_MODELS
    
    # Calculate total combinations
    total_combinations = len(detectors_to_run) * len(trackers_to_run) * len(reid_models_to_run)
    print(f"\nConfiguration:")
    print(f"  Detectors: {detectors_to_run}")
    print(f"  Trackers: {trackers_to_run}")
    print(f"  ReID Models: {reid_models_to_run}")
    print(f"  Total combinations: {total_combinations}")
    
    # Prepare output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Track progress
    completed = 0
    failed = 0
    start_time = time.time()
    
    # ----------------------------
    # Loop through detectors
    # ----------------------------
    for detector_name in detectors_to_run:
        print(f"\n{'='*60}")
        print(f"DETECTOR: {detector_name.upper()}")
        print(f"{'='*60}")
        
        # Create detector-specific output directory
        detector_output_dir = output_dir / detector_name
        detector_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize detector
        try:
            if detector_name == "ssd_mobilenetv2":
                detector = SSDDetector()
            elif detector_name.startswith("yolov8"):
                size = detector_name.replace("yolov8", "")
                detector = YOLOv8Detector(model_size=size)
            else:
                print(f"  Unknown detector: {detector_name}, skipping")
                continue
        except Exception as e:
            print(f"  ERROR loading detector {detector_name}: {e}")
            continue
        
        # ----------------------------
        # Loop through ReID models
        # ----------------------------
        for reid_model in reid_models_to_run:
            reid_clean = reid_model.replace(".pt", "").replace(".engine", "").replace(".onnx", "")
            print(f"\n  ReID: {reid_model}")
            
            # ----------------------------
            # Loop through trackers
            # ----------------------------
            for tracker_name in trackers_to_run:
                config_name = f"{detector_name}_{tracker_name}_{reid_clean}"
                output_file = detector_output_dir / f"{config_name}.txt"
                
                print(f"    [{completed+1}/{total_combinations}] {tracker_name}...", end=" ", flush=True)
                
                try:
                    # Initialize tracker
                    reid_weights = Path(reid_model)
                    tracker = create_tracker(tracker_name, reid_weights, device)
                    
                    # Process video
                    config_start = time.time()
                    success = process_video(
                        video_path, 
                        detector, 
                        tracker, 
                        output_file, 
                        args.conf
                    )
                    config_time = time.time() - config_start
                    
                    if success:
                        print(f"✓ ({config_time:.1f}s)")
                        completed += 1
                    else:
                        print("✗ (video error)")
                        failed += 1
                        
                except Exception as e:
                    print(f"✗ ({e})")
                    failed += 1
    
    # ----------------------------
    # Summary
    # ----------------------------
    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print("BENCHMARK COMPLETE")
    print(f"{'='*60}")
    print(f"Completed: {completed}/{total_combinations}")
    print(f"Failed: {failed}")
    print(f"Total time: {total_time/60:.1f} minutes")
    print(f"Results saved to: {output_dir}/")
    
    # List output structure
    print(f"\nOutput structure:")
    for detector_name in detectors_to_run:
        detector_dir = output_dir / detector_name
        if detector_dir.exists():
            file_count = len(list(detector_dir.glob("*.txt")))
            print(f"  {detector_name}/  ({file_count} files)")

if __name__ == "__main__":
    main()
