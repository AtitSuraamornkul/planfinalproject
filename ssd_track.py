import torchreid
import torch
import cv2
import numpy as np
import os
import pickle
from PIL import Image
from deep_sort_realtime.deepsort_tracker import DeepSort
from datetime import datetime

# --- 1. CONFIGURATION ---
WEBCAM_ID = 1  # 0 for default webcam, 1 for external camera, etc.
DETECTION_CONFIDENCE = 0.5  # SSD confidence threshold (0.3-0.6 recommended)
DETECTION_SKIP = 3  # Run detection every N frames (3-5 recommended), DeepSORT tracks in between
DETECTION_WIDTH = 300  # SSD MobileNet V2 native input size
DETECTION_HEIGHT = 300  # SSD MobileNet V2 native input size

# SSD MobileNet V2 model paths
MODEL_PATH = "ssd_mobilenet_v2_coco_2018_03_29/frozen_inference_graph.pb"
CONFIG_PATH = "ssd_mobilenet_v2_coco.pbtxt"

# Persistent Re-ID Gallery
GALLERY_PATH = "reid_gallery.pkl"  # Save embeddings to disk
REID_THRESHOLD = 0.25  # Cosine distance threshold for matching

# --- 2. SETUP HARDWARE DEVICE ---
print("Setting up device...")
if torch.backends.mps.is_available():
    device_str = "mps"
elif torch.cuda.is_available():
    device_str = "cuda"
else:
    device_str = "cpu"
print(f"Using device: {device_str}")
device = torch.device(device_str)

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
        
        # --- FIX: Initialize torchreid transforms ---
        # The _preprocess method uses self.transforms, which is defined here.
        # This replaces the unused self.mean and self.std variables.
        _, self.transforms = torchreid.data.transforms.build_transforms(
            height=256, width=128, is_train=False
        )
        # --- End of FIX ---

    def __call__(self, crops):
        """
        This method is called by DeepSORT.
        'crops' is a list of cropped images (NumPy arrays) from the detector.
        """
        if not crops:
            return np.array([])
            
        batch_tensor = self._preprocess(crops)
        
        with torch.no_grad():
            features = self.model(batch_tensor)
        
        return features.cpu().numpy()

    def _preprocess(self, crops):
        """Converts a list of OpenCV BGR crops to a PyTorch tensor batch."""
        batch_tensors = []
        for img_bgr in crops:
            # Ensure numpy array is contiguous and proper dtype
            img_bgr = np.ascontiguousarray(img_bgr, dtype=np.uint8)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img_rgb)
            img_tensor = self.transforms(img_pil) # This now works
            batch_tensors.append(img_tensor)
        
        if not batch_tensors:
            return torch.empty(0)
            
        batch_tensor = torch.stack(batch_tensors, dim=0).to(self.device)
        return batch_tensor

# --- 4. HELPER FUNCTION: SSD Detector ---
def detect_people_ssd(frame, ssd_net, confidence_thresh):
    """
    Runs SSD MobileNet V2 on a frame and returns a list of detections
    in the format DeepSORT expects: [([x,y,w,h], confidence, class_name)]
    """
    (h, w) = frame.shape[:2]
    
    # Create blob from image
    blob = cv2.dnn.blobFromImage(frame, size=(300, 300), swapRB=True, crop=False)
    ssd_net.setInput(blob)
    detections = ssd_net.forward()
    
    formatted_detections = []
    
    # Process detections
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        
        if confidence > confidence_thresh:
            class_id = int(detections[0, 0, i, 1])
            # Class 1 is 'person' in COCO dataset for TensorFlow models
            if class_id == 1:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x1, y1, x2, y2) = box.astype("int")
                
                # Convert to DeepSORT format: [x, y, w, h]
                tlwh = [x1, y1, x2 - x1, y2 - y1]
                
                # Ensure box is valid
                if tlwh[2] > 0 and tlwh[3] > 0:
                    formatted_detections.append((tlwh, float(confidence), "person"))
    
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
        
        embedding_norm = np.linalg.norm(embedding)
        if embedding_norm == 0:
            return None

        for person_id, data in self.gallery.items():
            for stored_emb in data['embeddings']:
                stored_emb_norm = np.linalg.norm(stored_emb)
                if stored_emb_norm == 0:
                    continue
                    
                # Compute cosine distance
                distance = 1 - np.dot(embedding, stored_emb) / (
                    embedding_norm * stored_emb_norm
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
            # Return existing person_id if we've seen this track before
            return self.track_to_person.get(track_id, None)
        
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
                if oldest_id in self.gallery:
                    del self.gallery[oldest_id]
            
            return person_id
    
    def remove_track(self, track_id):
        """Remove track mapping when track is deleted."""
        if track_id in self.track_to_person:
            del self.track_to_person[track_id]
    
    def get_person_id(self, track_id):
        """Get persistent person_id for a track_id."""
        return self.track_to_person.get(track_id, None)

# --- 6. HELPER FUNCTION: Extract Embeddings (Optimized) ---
def extract_embeddings_from_detections(detections, frame, embedder):
    """
    Extract embeddings for all detections in a single batch.
    Returns a list of embeddings in the same order as detections.
    """
    crops = []
    valid_detections = []
    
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
                crops.append(crop)
                valid_detections.append(detection)
            else:
                valid_detections.append(None) # Keep placeholder for order
        else:
            valid_detections.append(None) # Keep placeholder for order

    # Run batch embedding extraction
    if not crops:
        return []

    embeddings = embedder(crops)
    
    # Re-map embeddings to original detection list order
    final_embeddings = []
    emb_index = 0
    for det in detections:
        # This logic is simplified: assumes valid_detections maps 1:1
        # A more robust way would be needed if Nones were handled differently
        if emb_index < len(embeddings):
            final_embeddings.append(embeddings[emb_index])
            emb_index += 1
        else:
            # This case might happen if a crop was invalid
            final_embeddings.append(None) 
            
    # This simplified version assumes all valid detections produce an embedding
    # Let's adjust to be safer
    final_embeddings_map = {}
    crop_idx = 0
    for det in detections:
        tlwh_key = tuple(det[0]) # Use tlwh as a unique key
        
        x, y, w, h = [int(v) for v in tlwh_key]
        x = max(0, x)
        y = max(0, y)
        w = min(w, frame.shape[1] - x)
        h = min(h, frame.shape[0] - y)
        
        if w > 0 and h > 0 and frame[y:y+h, x:x+w].size > 0:
            if crop_idx < len(embeddings):
                final_embeddings_map[tlwh_key] = embeddings[crop_idx]
                crop_idx += 1
            else:
                final_embeddings_map[tlwh_key] = None
        else:
            final_embeddings_map[tlwh_key] = None
            
    return [final_embeddings_map.get(tuple(det[0]), None) for det in detections]


# --- 7. MAIN EXECUTION ---

# Load SSD MobileNet V2 Detector
print(f"Loading SSD MobileNet V2 detector...")
if not os.path.exists(MODEL_PATH) or not os.path.exists(CONFIG_PATH):
    print(f"Error: Model files not found.")
    print("Please download 'ssd_mobilenet_v2_coco_2018_03_29' and place files at:")
    print(f"  - {MODEL_PATH}")
    print(f"  - {CONFIG_PATH}")
    exit()

try:
    ssd_net = cv2.dnn.readNetFromTensorflow(MODEL_PATH, CONFIG_PATH)
    print("✓ SSD model loaded successfully")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# Initialize the OSNet Embedder
osnet_embedder = OSNetEmbedder(device=device_str)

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
print("Tracking all detected people with SSD MobileNet V2. Press 'q' to quit.")
print(f"Detection runs every {DETECTION_SKIP} frames for improved performance.")
print(f"Gallery will be saved to: {GALLERY_PATH}")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame from webcam.")
            break
        
        frame_count += 1
        
        detections = []
        embeddings = []
        
        # Run detection only every DETECTION_SKIP frames
        if frame_count % DETECTION_SKIP == 0:
            # 1. Resize frame for faster detection
            original_height, original_width = frame.shape[:2]
            frame_resized = cv2.resize(frame, (DETECTION_WIDTH, DETECTION_HEIGHT))
            detections = detect_people_ssd(frame_resized, ssd_net, DETECTION_CONFIDENCE)
            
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
        
        # 4. Update tracker with new detections and embeddings (or just predict)
        # Pass detections and embeds only on detection frames
        tracks = tracker.update_tracks(detections, frame=frame, embeds=embeddings)
        
        # 5. Update persistent Re-ID gallery
        current_track_ids = set()
        for i, track in enumerate(tracks):
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            current_track_ids.add(track_id)
            
            # If this was a detection frame, find matching embedding
            if frame_count % DETECTION_SKIP == 0:
                track_ltrb = track.to_ltrb()
                # Find the detection/embedding that matches this track
                for j, (det, emb) in enumerate(zip(detections, embeddings)):
                    if emb is None:
                        continue
                        
                    det_x1, det_y1 = det[0][0], det[0][1]
                    det_x2, det_y2 = det_x1 + det[0][2], det_y1 + det[0][3]
                    
                    # Simple IoU-like check (or centroid check)
                    track_cx = (track_ltrb[0] + track_ltrb[2]) / 2
                    track_cy = (track_ltrb[1] + track_ltrb[3]) / 2
                    
                    if (det_x1 < track_cx < det_x2) and (det_y1 < track_cy < det_y2):
                        reid_gallery.add_or_update_track(track_id, emb)
                        break # Found match for this track
            else:
                # Not a detection frame, just update track status
                reid_gallery.add_or_update_track(track_id, None)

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
            display_id = f"Person: {person_id}" if person_id is not None else f"ID: {track.track_id}"
            
            # Draw bounding box and ID for each person
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, display_id, (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Display the resulting frame
        cv2.imshow("SSD + DeepSORT + Persistent Re-ID", frame)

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
    if reid_gallery.gallery:
        print(f"Gallery saved with {len(reid_gallery.gallery)} people")

