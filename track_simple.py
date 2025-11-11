import torch
import cv2
import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort
from ultralytics import YOLO

# --- 1. CONFIGURATION ---
VIDEO_PATH = "ScreenRecording_10-22-2025 2-18-22 AM_1.mp4"
DETECTION_CONFIDENCE = 0.5
YOLO_MODEL = "yolov8n.pt"
DETECTION_WIDTH = 416  # Smaller resolution for faster detection
DETECTION_HEIGHT = 416

# --- 2. SETUP ---
print("Setting up...")
device = "cpu"
print(f"Using device: {device}")

# Load YOLO
print(f"Loading YOLOv8 detector ({YOLO_MODEL})...")
yolo_model = YOLO(YOLO_MODEL)
print(f"✓ YOLO model loaded")

# Initialize DeepSort WITHOUT embeddings (much faster - uses only IoU matching)
print("Initializing DeepSORT tracker (no Re-ID, IoU only)...")
tracker = DeepSort(
    max_age=30,
    n_init=3,
    nms_max_overlap=0.7,
    max_iou_distance=0.7,
    embedder="mobilenet",  # Use built-in fast embedder
    embedder_gpu=False
)

# --- 3. YOLO Detection Function ---
def detect_people_yolo(frame, yolo_model, confidence_thresh):
    """Run YOLOv8 and return detections in DeepSORT format."""
    results = yolo_model(frame, verbose=False, conf=confidence_thresh)
    
    formatted_detections = []
    for result in results:
        boxes = result.boxes
        for box in boxes:
            class_id = int(box.cls[0])
            if class_id == 0:  # person
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0])
                tlwh = [x1, y1, x2 - x1, y2 - y1]
                
                if tlwh[2] > 0 and tlwh[3] > 0:
                    formatted_detections.append((tlwh, confidence, "person"))
    
    return formatted_detections

# --- 4. MAIN LOOP ---
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"Error: Could not open video file {VIDEO_PATH}")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
delay = int(1000 / fps) if fps > 0 else 30

print("\n--- Starting Tracker ---")
print("Tracking with YOLOv8 + DeepSORT (MobileNet embeddings)")
print("Press 'q' to quit.")

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Video ended.")
        break
    
    frame_count += 1
    
    # Resize frame for faster detection
    original_height, original_width = frame.shape[:2]
    frame_resized = cv2.resize(frame, (DETECTION_WIDTH, DETECTION_HEIGHT))
    detections = detect_people_yolo(frame_resized, yolo_model, DETECTION_CONFIDENCE)
    
    # Scale bounding boxes back to original frame size
    scale_x = original_width / DETECTION_WIDTH
    scale_y = original_height / DETECTION_HEIGHT
    for det in detections:
        det[0][0] *= scale_x  # x
        det[0][1] *= scale_y  # y
        det[0][2] *= scale_x  # width
        det[0][3] *= scale_y  # height
    
    # Update tracker (embeddings computed automatically by DeepSORT's MobileNet)
    tracks = tracker.update_tracks(detections, frame=frame)
    
    # Draw tracked people
    for track in tracks:
        if not track.is_confirmed():
            continue
            
        ltrb = track.to_ltrb()
        (x1, y1, x2, y2) = [int(v) for v in ltrb]
        
        # Ensure coordinates are within frame bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        
        # Draw bounding box and ID
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"ID: {track.track_id}", (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Display frame
    cv2.imshow("YOLOv8 + DeepSORT Tracker", frame)
    
    if cv2.waitKey(delay) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("Tracking finished.")
