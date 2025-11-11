import torchreid
import torch
import cv2
import numpy as np
import os
from PIL import Image
from deep_sort_realtime.deepsort_tracker import DeepSort
from ultralytics import YOLO

# --- 1. CONFIGURATION ---
VIDEO_PATH = "ScreenRecording_10-22-2025 2-18-22 AM_1.mp4" # <--- !!! UPDATE THIS
DETECTION_CONFIDENCE = 0.5  # YOLO confidence threshold (0.3-0.6 recommended)
DETECTION_SKIP = 3  # Run detection every N frames (3-5 recommended), DeepSORT tracks in between
DETECTION_WIDTH = 416  # Resize frame to this width for detection (YOLO works well with 640)
DETECTION_HEIGHT = 416  # Resize frame to this height for detection (YOLO prefers square)
YOLO_MODEL = "yolov8n.pt"  # Options: yolov8n (fastest), yolov8s, yolov8m, yolov8l, yolov8x (most accurate)

# --- 2. SETUP HARDWARE DEVICE ---
print("Setting up device...")
if torch.backends.mps.is_available():
    device = "mps"
if torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
print(f"Using device: {device}")

# --- 3. HELPER CLASS: OSNet Embedder ---
class OSNetEmbedder:
    """
    A custom embedder class for deep-sort-realtime that uses torchreid's
    OSNet model to generate feature embeddings (fingerprints).
    """
    def __init__(self, model_name='resnet18', device='cpu'):
        print("Loading OSNet model for Re-ID (this may download weights)...")
        self.device = device
        
        # Load the OSNet model
        self.model = torchreid.models.build_model(
            name=model_name,
            num_classes=1,
            pretrained=True
        )
        self.model.eval()
        self.model.to(self.device)
        
        # Get the standard image transformations
        _, self.transforms = torchreid.data.transforms.build_transforms(
            height=256, width=128, is_train=False
        )

    def __call__(self, crops):
        """
        This method is called by DeepSORT.
        'crops' is a list of cropped images (NumPy arrays) from the detector.
        """
        batch_tensor = self._preprocess(crops)
        
        with torch.no_grad():
            features = self.model(batch_tensor)
        
        return features.cpu().numpy()

    def _preprocess(self, crops):
        """Converts a list of OpenCV BGR crops to a PyTorch tensor batch."""
        batch_tensors = []
        for img_bgr in crops:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img_rgb)
            img_tensor = self.transforms(img_pil)
            batch_tensors.append(img_tensor)
        
        batch_tensor = torch.stack(batch_tensors, dim=0).to(self.device)
        return batch_tensor

# --- 4. HELPER FUNCTION: YOLO Detector ---
def detect_people_yolo(frame, yolo_model, confidence_thresh):
    """
    Runs YOLOv8 on a frame and returns a list of detections
    in the format DeepSORT expects: [([x,y,w,h], confidence, class_name)]
    """
    # Run YOLO inference
    results = yolo_model(frame, verbose=False, conf=confidence_thresh)
    
    formatted_detections = []
    
    # Process detections
    for result in results:
        boxes = result.boxes
        for box in boxes:
            # Get class ID (0 = person in COCO dataset)
            class_id = int(box.cls[0])
            if class_id == 0:  # Only keep 'person' detections
                # Get bounding box coordinates (xyxy format)
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0])
                
                # Convert to DeepSORT format: [x, y, w, h]
                tlwh = [x1, y1, x2 - x1, y2 - y1]
                
                # Ensure box is valid
                if tlwh[2] > 0 and tlwh[3] > 0:
                    formatted_detections.append((tlwh, confidence, "person"))
    
    return formatted_detections

# --- 5. HELPER FUNCTION: Extract Embeddings ---
def extract_embedding(crop, embedder):
    """Extract a single embedding from a cropped image."""
    embedding = embedder([crop])
    return embedding[0]

def extract_embeddings_from_detections(detections, frame, embedder):
    """
    Extract embeddings for all detections.
    Returns a list of embeddings in the same order as detections.
    """
    embeddings = []
    for detection in detections:
        tlwh, conf, class_name = detection
        x, y, w, h = [int(v) for v in tlwh]
        
        # Ensure coordinates are within frame bounds
        x = max(0, x)
        y = max(0, y)
        w = min(w, frame.shape[1] - x)
        h = min(h, frame.shape[0] - y)
        
        if w > 0 and h > 0:
            crop = frame[y:y+h, x:x+w]
            if crop.size > 0:
                emb = extract_embedding(crop, embedder)
                embeddings.append(emb)
            else:
                embeddings.append(None)
        else:
            embeddings.append(None)
    
    return embeddings

# --- 6. MAIN EXECUTION ---

# Load YOLO Detector
print(f"Loading YOLOv8 detector ({YOLO_MODEL})...")
yolo_model = YOLO(YOLO_MODEL)
# Set device for YOLO
if device == "mps":
    # MPS support for YOLOv8
    yolo_model.to("mps")
elif device == "cuda":
    yolo_model.to("cuda")
print(f"✓ YOLO model loaded on {device}")

# Initialize the OSNet Embedder
osnet_embedder = OSNetEmbedder(device=device)

# Initialize DeepSort with robust Re-ID parameters
tracker = DeepSort(
    max_age=60,                 # Keep tracks alive longer during occlusions
    n_init=3,                    # Detections needed before confirming
    nms_max_overlap=0.7,         # Non-max suppression threshold
    max_iou_distance=0.7,        # Max IoU distance for matching
    max_cosine_distance=0.4,     # Embedding similarity threshold (more lenient for better Re-ID)
    nn_budget=30,               # Keep more embeddings per track for better Re-ID
    embedder=None,
    embedder_gpu=False
)

# Open video file
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"Error: Could not open video file {VIDEO_PATH}")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
delay = int(1000 / fps) if fps > 0 else 30

frame_count = 0
tracks = []  # Initialize tracks list (persists across frames)

print("\n--- Starting Tracker ---")
print("Tracking all detected people with YOLOv8. Press 'q' to quit.")
print(f"Detection runs every {DETECTION_SKIP} frames for improved performance.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Video ended.")
        break
    
    frame_count += 1
    
    # Run detection only every DETECTION_SKIP frames
    # Run detection only every DETECTION_SKIP frames
    if frame_count % DETECTION_SKIP == 0:
        # 1. Resize frame for faster detection
        original_height, original_width = frame.shape[:2]
        frame_resized = cv2.resize(frame, (DETECTION_WIDTH, DETECTION_HEIGHT))
        detections = detect_people_yolo(frame_resized, yolo_model, DETECTION_CONFIDENCE)
        
        # 2. Scale bounding boxes back to original frame size
        scale_x = original_width / DETECTION_WIDTH
        scale_y = original_height / DETECTION_HEIGHT
        for det in detections:
            det[0][0] *= scale_x  # x
            det[0][1] *= scale_y  # y
            det[0][2] *= scale_x  # width
            det[0][3] *= scale_y  # height
        
        # 3. Extract embeddings from ORIGINAL frame (better quality)
        embeddings = extract_embeddings_from_detections(detections, frame, osnet_embedder)
        
        # 4. Update tracker with new detections
        tracks = tracker.update_tracks(detections, frame=frame, embeds=embeddings)
    # If not a detection frame, just use the existing tracks (no update needed)

    # 5. Draw all tracked people on EVERY frame
    for track in tracks:
        if not track.is_confirmed():
            continue
            
        ltrb = track.to_ltrb()
        (x1, y1, x2, y2) = [int(v) for v in ltrb]
        
        # Ensure coordinates are within frame bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        
        # Draw bounding box and ID for each person
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"ID: {track.track_id}", (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Display the resulting frame
    cv2.imshow("YOLOv8 + DeepSORT + OSNet Tracker", frame)

    if cv2.waitKey(delay) & 0xFF == ord('q'):
        break

# --- 7. CLEANUP ---
cap.release()
cv2.destroyAllWindows()
print("Tracking finished.")
