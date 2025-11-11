import torch
import cv2
import numpy as np
import os
from ultralytics import YOLO
import time

# --- 1. CONFIGURATION ---
VIDEO_PATH = "ScreenRecording_10-22-2025 2-18-22 AM_1.mp4" # <--- !!! UPDATE THIS
# OUTPUT_VIDEO_PATH removed, will display live
DETECTION_CONFIDENCE = 0.5  # YOLO confidence threshold
# DETECTION_SKIP removed - we will detect on every frame
DETECTION_WIDTH = 640  # Resize frame to this width for detection (640 is often good for YOLOv8)
DETECTION_HEIGHT = 640 # Resize frame to this height for detection (640 is often good for YOLOv8)
YOLO_MODEL = "yolov8n.pt"  # Options: yolov8n (fastest), yolov8s, yolov8m, yolov8l, yolov8x (most accurate)

# --- 2. SETUP HARDWARE DEVICE ---
print("Setting up device...")
#if torch.backends.mps.is_available():
#    device_str = "mps" # Will be used on Mac
if torch.cuda.is_available():
    device_str = "cuda" # Will be used on systems with Nvidia GPU
else:
    device_str = "cpu"
print(f"Using device: {device_str}")
device = torch.device(device_str)

# --- 3. HELPER CLASS: OSNet Embedder ---
# This section has been completely removed.

# --- 4. HELPER FUNCTION: YOLO Detector ---
def detect_people_yolo(frame, yolo_model, confidence_thresh):
    """
    Runs YOLOv8 on a frame and returns a list of detections
    in [x1, y1, x2, y2] format.
    """
    results = yolo_model(
        frame, 
        verbose=False, 
        conf=confidence_thresh, 
        classes=0 # 0 is the 'person' class in COCO
    )
    
    formatted_detections = []
    
    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            # We can also add confidence if we want to display it
            # conf = float(box.conf[0])
            formatted_detections.append([x1, y1, x2, y2])
    
    return formatted_detections

# --- 5. MAIN EXECUTION ---

# Load YOLO Detector
print(f"Loading YOLOv8 detector ({YOLO_MODEL})...")
yolo_model = YOLO(YOLO_MODEL)
yolo_model.to(device)
print(f"✓ YOLO model loaded on {device_str}")

# Initialize the OSNet Embedder
# This section has been removed.

# Initialize DeepSort
# This section has been removed.

# Open video file
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"Error: Could not open video file {VIDEO_PATH}")
    exit()

# --- COLAB CHANGE 1: Setup Video Writer ---
# This section has been removed.

frame_count = 0
start_time = time.time()

print("\n--- Starting Detector ---")
print("Detecting all people. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Video ended.")
        break
    
    frame_count += 1
    
    # --- Detection now runs on every frame ---
    original_height, original_width = frame.shape[:2]
    frame_resized = cv2.resize(frame, (DETECTION_WIDTH, DETECTION_HEIGHT))
    
    # Detections are [x1, y1, x2, y2] in resized coordinates
    detections = detect_people_yolo(frame_resized, yolo_model, DETECTION_CONFIDENCE)
    
    scale_x = original_width / DETECTION_WIDTH
    scale_y = original_height / DETECTION_HEIGHT
    
    # 5. Draw all detected people on EVERY frame
    for det in detections:
        # Scale coordinates back to original frame size
        (x1, y1, x2, y2) = det
        x1 = int(x1 * scale_x)
        y1 = int(y1 * scale_y)
        x2 = int(x2 * scale_x)
        y2 = int(y2 * scale_y)

        # Ensure coordinates are within frame bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        
        # Draw bounding box and label
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, "Person", (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # --- CHANGED: Display frame in an open window ---
    cv2.imshow("YOLOv8 Live Detection", frame)
    # --- End of display logic ---

    if frame_count % 100 == 0:
        elapsed = time.time() - start_time
        if elapsed > 0:
            fps = frame_count / elapsed
            print(f"Processed {frame_count} frames... (FPS: {fps:.2f})")

    # --- CHANGED: waitKey(1) to show window and check for quit ---
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- 6. CLEANUP ---
end_time = time.time()
cap.release()
cv2.destroyAllWindows() # ADDED: Close all OpenCV windows
print("Detection finished.")
if end_time - start_time > 0:
    print(f"Total time: {end_time - start_time:.2f} seconds")
    print(f"Processed {frame_count} frames.")
    print(f"Average FPS: {frame_count / (end_time - start_time):.2f}")

