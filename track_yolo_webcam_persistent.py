import torchreid
import torch
import cv2
import numpy as np
import os
import pickle
from PIL import Image
from deep_sort_realtime.deepsort_tracker import DeepSort
from ultralytics import YOLO
from datetime import datetime

# --- 1. CONFIGURATION ---
WEBCAM_ID = 1  # 0 for default webcam, 1 for external camera, etc.
DETECTION_CONFIDENCE = 0.5  # YOLO confidence threshold (0.3-0.6 recommended)
DETECTION_SKIP = 3  # Run detection every N frames (3-5 recommended), DeepSORT tracks in between
DETECTION_WIDTH = 416  # Resize frame to this width for detection (YOLO works well with 640)
DETECTION_HEIGHT = 416  # Resize frame to this height for detection (YOLO prefers square)
YOLO_MODEL = "yolov8n.pt"  # Options: yolov8n (fastest), yolov8s, yolov8m, yolov8l, yolov8x (most accurate)

# Persistent Re-ID Gallery
GALLERY_PATH = "reid_gallery.pkl"  # Save embeddings to disk
REID_THRESHOLD = 0.25  # Cosine distance threshold for matching

# --- 2. SETUP HARDWARE DEVICE ---
print("Setting up device...")
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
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
    def __init__(self, model_name='osnet_x0_5', device='cpu'):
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
        
        # ImageNet normalization values
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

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
            # Resize to 256x128 (OSNet input size)
            img_resized = cv2.resize(img_bgr, (128, 256))
            
            # Convert BGR to RGB
            img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
            
            # Convert to float and normalize to [0, 1]
            img_float = img_rgb.astype(np.float32) / 255.0
            
            # Normalize with ImageNet mean and std
            img_normalized = (img_float - self.mean) / self.std
            
            # Convert to tensor (H, W, C) -> (C, H, W)
            img_transposed = img_normalized.transpose(2, 0, 1)
            # Fix for PyTorch/NumPy compatibility
            img_contiguous = np.ascontiguousarray(img_transposed, dtype=np.float32).copy()
            img_tensor = torch.as_tensor(img_contiguous, dtype=torch.float32)
            batch_tensors.append(img_tensor)
        
        batch_tensor = torch.stack(batch_tensors, dim=0).to(self.device)
        return batch_tensor

# --- 4. HELPER FUNCTION: YOLO Detector ---
def detect_people_yolo(frame, yolo_model, confidence_thresh):
    """
    Runs YOLOv8 on a frame and returns a list of detections
    in the format DeepSORT expects: [([x,y,w,h], confidence, class_name)]
    """
    # Run YOLO inference with stricter NMS to prevent duplicate detections
    results = yolo_model(frame, verbose=False, conf=confidence_thresh, iou=0.4)
    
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

# --- 5. PERSISTENT RE-ID GALLERY ---
class PersistentReIDGallery:
    """
    Stores embeddings of people who left the frame with persistent disk storage.
    Allows re-identification across sessions.
    """
    def __init__(self, gallery_path, reid_threshold=0.25, max_gallery_size=100):
        self.gallery_path = gallery_path
        self.reid_threshold = reid_threshold
        self.max_gallery_size = max_gallery_size
        self.gallery = {}  # {person_id: {'embeddings': [...], 'last_seen': timestamp}}
        self.next_person_id = 1
        self.track_to_person = {}  # Maps DeepSORT track_id to persistent person_id
        
        # Load existing gallery from disk
        self.load_gallery()
    
    def load_gallery(self):
        """Load gallery from disk if it exists."""
        if os.path.exists(self.gallery_path):
            try:
                with open(self.gallery_path, 'rb') as f:
                    data = pickle.load(f)
                    self.gallery = data.get('gallery', {})
                    self.next_person_id = data.get('next_person_id', 1)
                print(f"✓ Loaded {len(self.gallery)} people from gallery")
            except Exception as e:
                print(f"Warning: Could not load gallery: {e}")
                self.gallery = {}
                self.next_person_id = 1
        else:
            print("No existing gallery found - starting fresh")
    
    def save_gallery(self):
        """Save gallery to disk."""
        try:
            data = {
                'gallery': self.gallery,
                'next_person_id': self.next_person_id
            }
            with open(self.gallery_path, 'wb') as f:
                pickle.dump(data, f)
        except Exception as e:
            print(f"Warning: Could not save gallery: {e}")
    
    def match_embedding(self, embedding):
        """
        Try to match an embedding against the gallery.
        Returns person_id if match found, None otherwise.
        """
        if embedding is None or len(self.gallery) == 0:
            return None
        
        best_match_id = None
        best_distance = float('inf')
        
        # Ensure embedding is a proper numpy array
        embedding = np.asarray(embedding, dtype=np.float32)
        
        for person_id, data in self.gallery.items():
            for stored_emb in data['embeddings']:
                # Ensure stored embedding is proper numpy array
                stored_emb = np.asarray(stored_emb, dtype=np.float32)
                
                # Compute cosine distance
                distance = 1 - (embedding @ stored_emb) / (
                    np.linalg.norm(embedding) * np.linalg.norm(stored_emb) + 1e-8
                )
                
                if distance < best_distance:
                    best_distance = distance
                    best_match_id = person_id
        
        if best_distance < self.reid_threshold:
            return best_match_id
        return None
    
    def add_or_update_track(self, track_id, embedding):
        """
        Add or update a track's embedding.
        Returns the persistent person_id for this track.
        """
        if embedding is None:
            return None
        
        # If track already mapped to a person, update their embeddings
        if track_id in self.track_to_person:
            person_id = self.track_to_person[track_id]
            if person_id in self.gallery:
                self.gallery[person_id]['embeddings'].append(embedding)
                # Keep only last 10 embeddings
                if len(self.gallery[person_id]['embeddings']) > 10:
                    self.gallery[person_id]['embeddings'].pop(0)
                self.gallery[person_id]['last_seen'] = datetime.now()
            return person_id
        
        # New track - try to match against gallery
        matched_person_id = self.match_embedding(embedding)
        
        if matched_person_id is not None:
            # Recognized returning person
            self.track_to_person[track_id] = matched_person_id
            self.gallery[matched_person_id]['embeddings'].append(embedding)
            self.gallery[matched_person_id]['last_seen'] = datetime.now()
            print(f"✓ Recognized returning person: ID {matched_person_id}")
            return matched_person_id
        else:
            # New person - assign new ID
            person_id = self.next_person_id
            self.next_person_id += 1
            self.track_to_person[track_id] = person_id
            self.gallery[person_id] = {
                'embeddings': [embedding],
                'last_seen': datetime.now()
            }
            print(f"✓ New person detected: ID {person_id}")
            
            # Limit gallery size
            if len(self.gallery) > self.max_gallery_size:
                # Remove oldest person
                oldest_id = min(self.gallery.keys(), 
                              key=lambda k: self.gallery[k]['last_seen'])
                del self.gallery[oldest_id]
            
            return person_id
    
    def remove_track(self, track_id):
        """Remove track mapping when track is deleted."""
        if track_id in self.track_to_person:
            del self.track_to_person[track_id]
    
    def get_person_id(self, track_id):
        """Get persistent person_id for a track_id."""
        return self.track_to_person.get(track_id, None)

# --- 6. HELPER FUNCTION: Extract Embeddings ---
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

# --- 7. MAIN EXECUTION ---

# Load YOLO Detector
print(f"Loading YOLOv8 detector ({YOLO_MODEL})...")
yolo_model = YOLO(YOLO_MODEL)
# Set device for YOLO
if device == "mps":
    yolo_model.to("mps")
elif device == "cuda":
    yolo_model.to("cuda")
print(f"✓ YOLO model loaded on {device}")

# Initialize the OSNet Embedder
osnet_embedder = OSNetEmbedder(device=device)

# Initialize Persistent Re-ID Gallery
reid_gallery = PersistentReIDGallery(GALLERY_PATH, reid_threshold=REID_THRESHOLD)

# Initialize DeepSort with robust Re-ID parameters
tracker = DeepSort(
    max_age=20,                  # Keep tracks alive longer for better Re-ID (balanced)
    n_init=3,                    # Detections needed before confirming
    nms_max_overlap=0.3,         # Non-max suppression threshold (stricter to prevent duplicates)
    max_iou_distance=0.7,        # Max IoU distance for matching
    max_cosine_distance=0.35,    # Embedding similarity threshold for Re-ID (stricter)
    nn_budget=100,               # Store more embeddings per track for better Re-ID
    embedder=None,               # Must be None - we pass embeddings manually
    embedder_gpu=False
)

# Open webcam
print(f"Opening webcam (ID: {WEBCAM_ID})...")
cap = cv2.VideoCapture(WEBCAM_ID)
if not cap.isOpened():
    print(f"Error: Could not open webcam with ID {WEBCAM_ID}")
    exit()

# Set webcam resolution (optional - adjust as needed)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("✓ Webcam opened successfully")

frame_count = 0
tracks = []  # Initialize tracks list (persists across frames)
previous_track_ids = set()

print("\n--- Starting Real-Time Tracker with Persistent Re-ID ---")
print("Tracking all detected people with YOLOv8. Press 'q' to quit.")
print(f"Detection runs every {DETECTION_SKIP} frames for improved performance.")
print(f"Gallery will be saved to: {GALLERY_PATH}")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame from webcam.")
            break
        
        frame_count += 1
        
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
            
            # 4. Update tracker with new detections and embeddings
            tracks = tracker.update_tracks(detections, frame=frame, embeds=embeddings)
            
            # 5. Update persistent Re-ID gallery
            current_track_ids = set()
            for i, track in enumerate(tracks):
                if track.is_confirmed():
                    track_id = track.track_id
                    current_track_ids.add(track_id)
                    
                    # Get embedding for this track (match by position)
                    track_ltrb = track.to_ltrb()
                    for j, (det, emb) in enumerate(zip(detections, embeddings)):
                        det_x1, det_y1 = det[0][0], det[0][1]
                        det_x2, det_y2 = det_x1 + det[0][2], det_y1 + det[0][3]
                        
                        # Check if detection matches track position
                        if (abs(det_x1 - track_ltrb[0]) < 20 and 
                            abs(det_y1 - track_ltrb[1]) < 20):
                            reid_gallery.add_or_update_track(track_id, emb)
                            break
            
            # 6. Clean up deleted tracks
            deleted_track_ids = previous_track_ids - current_track_ids
            for track_id in deleted_track_ids:
                reid_gallery.remove_track(track_id)
            
            previous_track_ids = current_track_ids
        
        # 7. Draw all tracked people on EVERY frame with persistent IDs
        for track in tracks:
            if not track.is_confirmed():
                continue
                
            ltrb = track.to_ltrb()
            (x1, y1, x2, y2) = [int(v) for v in ltrb]
            
            # Ensure coordinates are within frame bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
            
            # Get persistent person ID
            person_id = reid_gallery.get_person_id(track.track_id)
            display_id = person_id if person_id is not None else track.track_id
            
            # Draw bounding box and ID for each person
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"Person: {display_id}", (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Display the resulting frame
        cv2.imshow("YOLO + DeepSORT + Persistent Re-ID", frame)

        # Press 'q' to quit (1ms wait for responsiveness)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("\nInterrupted by user")

finally:
    # --- 8. CLEANUP ---
    print("\nSaving gallery...")
    reid_gallery.save_gallery()
    cap.release()
    cv2.destroyAllWindows()
    print("Tracking finished.")
    print(f"Gallery saved with {len(reid_gallery.gallery)} people")
