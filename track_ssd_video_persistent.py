import torchreid
import torch
import cv2
import numpy as np
import os
import pickle
from PIL import Image
from deep_sort_realtime.deepsort_tracker import DeepSort
from datetime import datetime, timedelta

# --- 1. CONFIGURATION ---
VIDEO_PATH = "videos/X_ftaOSU2gGYIrVnE0wrPi-UNlFIsoIXN_6I-o4E0fo.MP4"  # Input video file
OUTPUT_VIDEO_PATH = "videos/output/output_tracked2.mp4"  # Output video file (set to None to disable saving)
DETECTION_CONFIDENCE = 0.6  # SSD confidence threshold (higher = more stable detections)
DETECTION_SKIP = 2  # Run detection every N frames (more frequent = better tracking)
DETECTION_WIDTH = 300  # SSD MobileNet V2 native input size
DETECTION_HEIGHT = 300  # SSD MobileNet V2 native input size

# SSD MobileNet V2 model paths
MODEL_PATH = "ssd_mobilenet_v2_coco_2018_03_29/frozen_inference_graph.pb"
CONFIG_PATH = "ssd_mobilenet_v2_coco.pbtxt"

# Persistent Re-ID Gallery
GALLERY_PATH = "reid_gallery_video.pkl"  # Save embeddings to disk
REID_THRESHOLD = 0.10  # Cosine distance threshold (LOWER = stricter matching, prevents wrong ID assignment)
MIN_SPATIAL_DISTANCE = 150  # Minimum pixel distance to consider as different person (prevents ID swap when close)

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
            
            # Fix for PyTorch/NumPy compatibility - create a copy to ensure proper type
            img_contiguous = np.ascontiguousarray(img_transposed, dtype=np.float32).copy()
            
            # Alternative approach: create tensor directly from the contiguous array
            img_tensor = torch.as_tensor(img_contiguous, dtype=torch.float32)
            batch_tensors.append(img_tensor)
        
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
            print("✓ Starting with fresh gallery")
    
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
        Try to match an embedding against the gallery using vectorized operations.
        Returns person_id if match found, None otherwise.
        """
        if embedding is None or len(self.gallery) == 0:
            return None
        
        best_match_id = None
        best_distance = float('inf')
        
        # Ensure embedding is a proper numpy array and normalize
        embedding = np.asarray(embedding, dtype=np.float32)
        embedding_norm = embedding / (np.linalg.norm(embedding) + 1e-8)
        
        for person_id, data in self.gallery.items():
            if not data['embeddings']:
                continue
            
            # Stack all embeddings for this person and ensure proper type
            stored_embeds = np.asarray(data['embeddings'], dtype=np.float32)
            
            # Normalize stored embeddings
            norms = np.linalg.norm(stored_embeds, axis=1, keepdims=True)
            stored_embeds_norm = stored_embeds / (norms + 1e-8)
            
            # Compute cosine distances (vectorized) using matmul for clarity
            similarities = stored_embeds_norm @ embedding_norm
            distances = 1 - similarities
            
            min_distance = np.min(distances)
            
            if min_distance < best_distance:
                best_distance = min_distance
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
            print(f"✓ [Frame {frame_count}] Recognized returning person: ID {matched_person_id}")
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
            print(f"✓ [Frame {frame_count}] New person detected: ID {person_id}")
            
            # Limit gallery size - only remove untracked people
            if len(self.gallery) > self.max_gallery_size:
                tracked_person_ids = set(self.track_to_person.values())
                untracked_ids = [pid for pid in self.gallery.keys() 
                               if pid not in tracked_person_ids]
                
                if untracked_ids:
                    oldest_id = min(untracked_ids, 
                                  key=lambda k: self.gallery[k]['last_seen'])
                    del self.gallery[oldest_id]
                    print(f"Removed person {oldest_id} from gallery (capacity limit)")
            
            return person_id
    
    def remove_track(self, track_id):
        """Remove track mapping when track is deleted."""
        if track_id in self.track_to_person:
            del self.track_to_person[track_id]
    
    def get_person_id(self, track_id):
        """Get persistent person_id for a track_id."""
        return self.track_to_person.get(track_id, None)
    
    def cleanup_old_entries(self, days_threshold=30):
        """Remove people not seen in the last N days."""
        cutoff_time = datetime.now() - timedelta(days=days_threshold)
        to_remove = []
        
        for person_id, data in self.gallery.items():
            if data['last_seen'] < cutoff_time:
                to_remove.append(person_id)
        
        for person_id in to_remove:
            del self.gallery[person_id]
        
        if to_remove:
            print(f"Cleaned up {len(to_remove)} old gallery entries")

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

# Validate model files exist
if not os.path.exists(MODEL_PATH):
    print(f"Error: Model file not found: {MODEL_PATH}")
    print("Please download SSD MobileNet V2 from TensorFlow Model Zoo")
    exit()

if not os.path.exists(CONFIG_PATH):
    print(f"Error: Config file not found: {CONFIG_PATH}")
    print("Please ensure the config file is in the correct location")
    exit()

# Validate input video exists
if not os.path.exists(VIDEO_PATH):
    print(f"Error: Video file not found: {VIDEO_PATH}")
    print(f"Please ensure the video file exists at: {VIDEO_PATH}")
    exit()

# Load SSD MobileNet V2 Detector
print(f"Loading SSD MobileNet V2 detector...")
try:
    ssd_net = cv2.dnn.readNetFromTensorflow(MODEL_PATH, CONFIG_PATH)
    print("✓ SSD model loaded successfully")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# Initialize the OSNet Embedder
osnet_embedder = OSNetEmbedder(device=device)

# Delete old gallery file to start fresh each time
if os.path.exists(GALLERY_PATH):
    try:
        os.remove(GALLERY_PATH)
        print(f"✓ Deleted old gallery file: {GALLERY_PATH}")
    except Exception as e:
        print(f"Warning: Could not delete old gallery: {e}")

# Initialize Persistent Re-ID Gallery (will start fresh)
reid_gallery = PersistentReIDGallery(GALLERY_PATH, reid_threshold=REID_THRESHOLD)

# Initialize DeepSort with STRICT Re-ID parameters to prevent ID swapping
tracker = DeepSort(
    max_age=15,                  # Shorter lifespan - prevents keeping wrong tracks alive
    n_init=4,                    # More detections before confirming - reduces false positives
    nms_max_overlap=0.2,         # Stricter NMS - prevents duplicate detections
    max_iou_distance=0.5,        # Stricter IoU matching - prevents confusing nearby people
    max_cosine_distance=0.25,    # STRICTER embedding matching in DeepSORT (was 0.35)
    nn_budget=100,               # Store more embeddings per track for better Re-ID
    embedder=None,               # Must be None - we pass embeddings manually
    embedder_gpu=False
)

# Open video file
print(f"Opening video: {VIDEO_PATH}...")
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"Error: Could not open video file: {VIDEO_PATH}")
    exit()

# Get video properties
fps = int(cap.get(cv2.CAP_PROP_FPS))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"✓ Video opened successfully")
print(f"  Resolution: {frame_width}x{frame_height}")
print(f"  FPS: {fps}")
print(f"  Total frames: {total_frames}")
print(f"  Duration: {total_frames/fps:.2f} seconds")

# Initialize video writer if output is enabled
video_writer = None
if OUTPUT_VIDEO_PATH:
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (frame_width, frame_height))
    print(f"✓ Output will be saved to: {OUTPUT_VIDEO_PATH}")

frame_count = 0
tracks = []  # Initialize tracks list (persists across frames)
previous_track_ids = set()

print("\n--- Starting Video Tracker with Persistent Re-ID ---")
print("Tracking all detected people with SSD MobileNet V2. Press 'q' to quit early.")
print(f"Detection runs every {DETECTION_SKIP} frames for improved performance.")
print(f"Gallery will be saved to: {GALLERY_PATH}\n")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("\n✓ Reached end of video")
            break
        
        frame_count += 1
        
        # Progress indicator
        if frame_count % 30 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"Processing: {frame_count}/{total_frames} frames ({progress:.1f}%) - {len(reid_gallery.gallery)} people tracked")
        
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
            
            # 4. Update tracker with new detections and embeddings
            tracks = tracker.update_tracks(detections, frame=frame, embeds=embeddings)
            
            # 5. Update persistent Re-ID gallery
            current_track_ids = set()
            for i, track in enumerate(tracks):
                if track.is_confirmed():
                    track_id = track.track_id
                    current_track_ids.add(track_id)
                    
                    # Try to get embedding from track's detection index
                    embedding_to_use = None
                    
                    # Method 1: Use detection index if available
                    if hasattr(track, 'det_ind') and track.det_ind is not None:
                        det_idx = track.det_ind
                        if det_idx < len(embeddings) and embeddings[det_idx] is not None:
                            embedding_to_use = embeddings[det_idx]
                    
                    # Method 2: Fallback - match by position
                    if embedding_to_use is None:
                        track_ltrb = track.to_ltrb()
                        for j, (det, emb) in enumerate(zip(detections, embeddings)):
                            if emb is None:
                                continue
                            det_x1, det_y1 = det[0][0], det[0][1]
                            det_x2, det_y2 = det_x1 + det[0][2], det_y1 + det[0][3]
                            
                            # Check if detection matches track position (with tolerance)
                            if (abs(det_x1 - track_ltrb[0]) < 30 and 
                                abs(det_y1 - track_ltrb[1]) < 30):
                                embedding_to_use = emb
                                break
                    
                    # Update gallery if we have an embedding
                    if embedding_to_use is not None:
                        reid_gallery.add_or_update_track(track_id, embedding_to_use)
            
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
        
        # Add frame counter to video
        cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Write frame to output video if enabled
        if video_writer:
            video_writer.write(frame)

        # Display the resulting frame (optional - can comment out for faster processing)
        cv2.imshow("SSD + DeepSORT + Persistent Re-ID (Video)", frame)

        # Press 'q' to quit early (1ms wait)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n⚠ Interrupted by user")
            break

except KeyboardInterrupt:
    print("\n⚠ Interrupted by user")

finally:
    # --- 8. CLEANUP ---
    print("\n--- Processing Complete ---")
    print(f"Processed {frame_count}/{total_frames} frames")
    print("Saving gallery...")
    reid_gallery.save_gallery()
    cap.release()
    if video_writer:
        video_writer.release()
        print(f"✓ Output video saved to: {OUTPUT_VIDEO_PATH}")
    cv2.destroyAllWindows()
    print("Tracking finished.")
    print(f"Gallery saved with {len(reid_gallery.gallery)} people")
