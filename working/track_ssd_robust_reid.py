"""
Enhanced Re-ID tracker with spatial constraints for crowded scenes
Uses multiple strategies to prevent ID switching
"""
import torchreid
import torch
import cv2
import numpy as np
import os
import pickle
from deep_sort_realtime.deepsort_tracker import DeepSort
from datetime import datetime, timedelta

# --- 1. CONFIGURATION ---
VIDEO_PATH = "videos/X_ftaOSU2gGYIrVnE0wrPi-UNlFIsoIXN_6I-o4E0fo.MP4"
OUTPUT_VIDEO_PATH = "videos/output/output_robust_reid.mp4"
DETECTION_CONFIDENCE = 0.55  # Higher for crowded scenes
DETECTION_SKIP = 1  # Detect every frame to prevent stale tracking and ID switches
DETECTION_WIDTH = 300
DETECTION_HEIGHT = 300

# SSD MobileNet V2 model paths
MODEL_PATH = "ssd_mobilenet_v2_coco_2018_03_29/frozen_inference_graph.pb"
CONFIG_PATH = "ssd_mobilenet_v2_coco.pbtxt"

# Enhanced Re-ID parameters for crowded scenes
GALLERY_PATH = "robust_reid_gallery.pkl"
REID_THRESHOLD = 0.2  # Very strict for crowded scenes
MIN_SPATIAL_DISTANCE = None  # Will be calculated dynamically based on frame size
MIN_EMBEDDING_QUALITY = 0.3  # Minimum quality threshold (discard poor crops)
MAX_TRACK_AGE = 20  # Shorter for crowded scenes

# --- 2. SETUP DEVICE ---
print("Setting up device...")
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
print(f"Using device: {device}")

# --- 3. ENHANCED OSNet EMBEDDER WITH QUALITY CHECKING ---
class EnhancedOSNetEmbedder:
    """OSNet embedder with quality checking for better Re-ID."""
    
    def __init__(self, model_name='osnet_x1_0', device='cpu'):  # Using larger model
        print("Loading Enhanced OSNet model for Re-ID...")
        self.device = device
        self.model = torchreid.models.build_model(
            name=model_name,
            num_classes=1,
            pretrained=True
        )
        self.model.eval()
        self.model.to(self.device)
        
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def check_quality(self, crop):
        """
        Check if crop is good quality for Re-ID.
        Returns quality score (0-1), higher is better.
        """
        if crop.size == 0 or crop.shape[0] < 30 or crop.shape[1] < 15:
            return 0.0
        
        # Check blur (Laplacian variance)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        blur_score = min(laplacian_var / 500.0, 1.0)  # Normalize
        
        # Check size (prefer larger crops)
        size_score = min((crop.shape[0] * crop.shape[1]) / 10000.0, 1.0)
        
        # Combined quality
        quality = (blur_score * 0.6 + size_score * 0.4)
        return quality

    def __call__(self, crops):
        """Extract embeddings with quality filtering."""
        batch_tensor = []
        qualities = []
        
        for img_bgr in crops:
            quality = self.check_quality(img_bgr)
            qualities.append(quality)
            
            if quality < MIN_EMBEDDING_QUALITY:
                # Skip low quality crops
                continue
            
            # Resize to 256x128 (OSNet input size)
            img_resized = cv2.resize(img_bgr, (128, 256))
            img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
            img_float = img_rgb.astype(np.float32) / 255.0
            img_normalized = (img_float - self.mean) / self.std
            img_transposed = img_normalized.transpose(2, 0, 1)
            img_contiguous = np.ascontiguousarray(img_transposed, dtype=np.float32).copy()
            img_tensor = torch.as_tensor(img_contiguous, dtype=torch.float32)
            batch_tensor.append(img_tensor)
        
        if len(batch_tensor) == 0:
            return [None] * len(crops), qualities
        
        batch = torch.stack(batch_tensor, dim=0).to(self.device)
        
        with torch.no_grad():
            features = self.model(batch)
        
        # Map features back to original crop indices
        embeddings = []
        feature_idx = 0
        for quality in qualities:
            if quality >= MIN_EMBEDDING_QUALITY:
                embeddings.append(features.cpu().numpy()[feature_idx])
                feature_idx += 1
            else:
                embeddings.append(None)
        
        return embeddings, qualities

# --- 4. SPATIAL-AWARE RE-ID GALLERY ---
class SpatialAwareReIDGallery:
    """Gallery with spatial constraints to prevent ID confusion in crowds."""
    
    def __init__(self, gallery_path, reid_threshold=0.2, min_spatial_distance=200):
        self.gallery_path = gallery_path
        self.reid_threshold = reid_threshold
        self.min_spatial_distance = min_spatial_distance
        self.gallery = {}
        self.next_person_id = 1
        self.track_to_person = {}
        self.track_positions = {}  # Track last known positions
        
        if os.path.exists(gallery_path):
            try:
                os.remove(gallery_path)
                print(f"✓ Starting with fresh gallery")
            except:
                pass
    
    def _calculate_distance(self, pos1, pos2):
        """Calculate Euclidean distance between two positions."""
        return np.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
    
    def _get_bbox_center(self, bbox):
        """Get center point of bounding box [x1, y1, x2, y2]."""
        return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
    
    def match_embedding(self, embedding, position=None):
        """
        Match embedding with spatial constraint.
        position: (x, y) center of bounding box
        """
        if embedding is None or len(self.gallery) == 0:
            return None
        
        best_match_id = None
        best_distance = float('inf')
        
        embedding = np.asarray(embedding, dtype=np.float32)
        embedding_norm = embedding / (np.linalg.norm(embedding) + 1e-8)
        
        for person_id, data in self.gallery.items():
            if not data['embeddings']:
                continue
            
            # Check spatial constraint if position provided
            if position is not None and 'last_position' in data:
                spatial_dist = self._calculate_distance(position, data['last_position'])
                if spatial_dist > self.min_spatial_distance:
                    # Too far away - likely different person
                    continue
            
            # Check appearance similarity
            stored_embeds = np.asarray(data['embeddings'], dtype=np.float32)
            norms = np.linalg.norm(stored_embeds, axis=1, keepdims=True)
            stored_embeds_norm = stored_embeds / (norms + 1e-8)
            similarities = stored_embeds_norm @ embedding_norm
            distances = 1 - similarities
            min_distance = np.min(distances)
            
            if min_distance < best_distance:
                best_distance = min_distance
                best_match_id = person_id
        
        if best_distance < self.reid_threshold:
            return best_match_id
        return None
    
    def add_or_update_track(self, track_id, embedding, bbox, quality=1.0):
        """
        Add or update track with spatial awareness.
        bbox: [x1, y1, x2, y2]
        quality: embedding quality score
        """
        if embedding is None:
            return None
        
        position = self._get_bbox_center(bbox)
        self.track_positions[track_id] = position
        
        # If track already mapped
        if track_id in self.track_to_person:
            person_id = self.track_to_person[track_id]
            if person_id in self.gallery:
                # Only add high-quality embeddings
                if quality >= MIN_EMBEDDING_QUALITY:
                    self.gallery[person_id]['embeddings'].append(embedding)
                    if len(self.gallery[person_id]['embeddings']) > 20:  # Keep more for robustness
                        self.gallery[person_id]['embeddings'].pop(0)
                self.gallery[person_id]['last_position'] = position
                self.gallery[person_id]['last_seen'] = datetime.now()
            return person_id
        
        # New track - try spatial-aware matching
        matched_person_id = self.match_embedding(embedding, position)
        
        if matched_person_id is not None:
            self.track_to_person[track_id] = matched_person_id
            if quality >= MIN_EMBEDDING_QUALITY:
                self.gallery[matched_person_id]['embeddings'].append(embedding)
            self.gallery[matched_person_id]['last_position'] = position
            self.gallery[matched_person_id]['last_seen'] = datetime.now()
            return matched_person_id
        else:
            # New person
            person_id = self.next_person_id
            self.next_person_id += 1
            self.track_to_person[track_id] = person_id
            self.gallery[person_id] = {
                'embeddings': [embedding] if quality >= MIN_EMBEDDING_QUALITY else [],
                'last_position': position,
                'last_seen': datetime.now()
            }
            return person_id
    
    def remove_track(self, track_id):
        """Remove track mapping."""
        if track_id in self.track_to_person:
            del self.track_to_person[track_id]
        if track_id in self.track_positions:
            del self.track_positions[track_id]
    
    def get_person_id(self, track_id):
        """Get persistent person_id for a track_id."""
        return self.track_to_person.get(track_id, None)
    
    def save(self):
        """Save gallery to disk."""
        try:
            # Convert datetime objects for serialization
            serializable_gallery = {}
            for person_id, data in self.gallery.items():
                serializable_gallery[person_id] = {
                    'embeddings': data['embeddings'],
                    'last_position': data['last_position'],
                    'last_seen': data['last_seen'].isoformat() if 'last_seen' in data else None
                }
            
            save_data = {
                'gallery': serializable_gallery,
                'next_person_id': self.next_person_id
            }
            
            with open(self.gallery_path, 'wb') as f:
                pickle.dump(save_data, f)
            return True
        except Exception as e:
            print(f"⚠ Failed to save gallery: {e}")
            return False

# --- 5. SSD DETECTOR ---
def detect_people_ssd(frame, ssd_net, confidence_thresh):
    """Run SSD detection."""
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, size=(300, 300), swapRB=True, crop=False)
    ssd_net.setInput(blob)
    detections = ssd_net.forward()
    
    formatted_detections = []
    
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        
        if confidence > confidence_thresh:
            class_id = int(detections[0, 0, i, 1])
            if class_id == 1:  # Person
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x1, y1, x2, y2) = box.astype("int")
                tlwh = [x1, y1, x2 - x1, y2 - y1]
                
                if tlwh[2] > 0 and tlwh[3] > 0:
                    formatted_detections.append((tlwh, float(confidence), "person"))
    
    return formatted_detections

def extract_embeddings_with_quality(detections, frame, embedder):
    """Extract embeddings with quality scores."""
    crops = []
    for detection in detections:
        tlwh, conf, class_name = detection
        x, y, w, h = [int(v) for v in tlwh]
        x = max(0, x)
        y = max(0, y)
        w = min(w, frame.shape[1] - x)
        h = min(h, frame.shape[0] - y)
        
        if w > 0 and h > 0:
            crop = frame[y:y+h, x:x+w]
            crops.append(crop if crop.size > 0 else np.zeros((30, 15, 3), dtype=np.uint8))
        else:
            crops.append(np.zeros((30, 15, 3), dtype=np.uint8))
    
    embeddings, qualities = embedder(crops)
    return embeddings, qualities

# --- 6. MAIN EXECUTION ---

if not os.path.exists(VIDEO_PATH):
    print(f"Error: Video file not found: {VIDEO_PATH}")
    exit()

print(f"Loading SSD MobileNet V2 detector...")
try:
    ssd_net = cv2.dnn.readNetFromTensorflow(MODEL_PATH, CONFIG_PATH)
    print("✓ SSD model loaded successfully")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# Use larger OSNet model for better Re-ID
embedder = EnhancedOSNetEmbedder(model_name='osnet_x1_0', device=device)

# Spatial-aware gallery (will be initialized after video is opened)
reid_gallery = None

# DeepSORT with VERY strict parameters for crowded scenes
tracker = DeepSort(
    max_age=MAX_TRACK_AGE,       # Shorter lifetime
    n_init=2,                     # Lower for faster confirmation (was 5)
    nms_max_overlap=0.15,         # Very strict NMS (prevent duplicates)
    max_iou_distance=0.4,         # Stricter position matching
    max_cosine_distance=0.20,     # Stricter DeepSORT Re-ID
    nn_budget=150,                # Store more embeddings
    embedder=None,
    embedder_gpu=False
)

# Open video
print(f"Opening video: {VIDEO_PATH}...")
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"Error: Could not open video")
    exit()

fps = int(cap.get(cv2.CAP_PROP_FPS))
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"✓ Video opened: {frame_width}x{frame_height}, {fps} FPS, {total_frames} frames")

# Calculate dynamic spatial distance (20% of smallest frame dimension)
dynamic_spatial_distance = int(min(frame_width, frame_height) * 0.2)
print(f"✓ Dynamic spatial distance: {dynamic_spatial_distance}px")

# Initialize spatial-aware gallery with dynamic distance
reid_gallery = SpatialAwareReIDGallery(
    GALLERY_PATH,
    reid_threshold=REID_THRESHOLD,
    min_spatial_distance=dynamic_spatial_distance
)

video_writer = None
if OUTPUT_VIDEO_PATH:
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (frame_width, frame_height))
    print(f"✓ Output: {OUTPUT_VIDEO_PATH}")

print("\n--- Enhanced Tracker with Spatial Constraints ---")
print(f"Re-ID Threshold: {REID_THRESHOLD} (very strict)")
print(f"Spatial Distance: {dynamic_spatial_distance}px (dynamic, prevents ID confusion)")
print(f"Quality Threshold: {MIN_EMBEDDING_QUALITY} (discards poor crops)")
print("Detection every frame for maximum accuracy\n")

frame_count = 0
tracks = []
previous_track_ids = set()

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("\n✓ Reached end of video")
            break
        
        frame_count += 1
        
        if frame_count % 30 == 0:
            progress = (frame_count / total_frames) * 100
            print(f"Processing: {frame_count}/{total_frames} ({progress:.1f}%) - {len(reid_gallery.gallery)} people")
            # Save gallery periodically
            if len(reid_gallery.gallery) > 0:
                reid_gallery.save()
        
        if frame_count % DETECTION_SKIP == 0:
            # Detect
            original_height, original_width = frame.shape[:2]
            frame_resized = cv2.resize(frame, (DETECTION_WIDTH, DETECTION_HEIGHT))
            detections = detect_people_ssd(frame_resized, ssd_net, DETECTION_CONFIDENCE)
            
            # Scale boxes back
            scale_x = original_width / DETECTION_WIDTH
            scale_y = original_height / DETECTION_HEIGHT
            for det in detections:
                det[0][0] *= scale_x
                det[0][1] *= scale_y
                det[0][2] *= scale_x
                det[0][3] *= scale_y
            
            # Extract embeddings with quality checking
            embeddings, qualities = extract_embeddings_with_quality(detections, frame, embedder)
            
            # Update tracker
            tracks = tracker.update_tracks(detections, frame=frame, embeds=embeddings)
            
            # Update spatial-aware gallery
            current_track_ids = set()
            for i, track in enumerate(tracks):
                # Process ALL tracks (confirmed AND tentative) for Re-ID
                track_id = track.track_id
                is_confirmed = track.is_confirmed()
                
                if is_confirmed:
                    current_track_ids.add(track_id)
                
                # Get embedding and bbox
                embedding_to_use = None
                quality = 0.0
                bbox = track.to_ltrb()
                
                if hasattr(track, 'det_ind') and track.det_ind is not None:
                    det_idx = track.det_ind
                    # det_idx aligns with embeddings array (None for low-quality crops)
                    if det_idx < len(embeddings) and embeddings[det_idx] is not None:
                        embedding_to_use = embeddings[det_idx]
                        quality = qualities[det_idx] if det_idx < len(qualities) else 0.0
                
                # Add to gallery (even for tentative tracks to enable Re-ID)
                if embedding_to_use is not None:
                    reid_gallery.add_or_update_track(track_id, embedding_to_use, bbox, quality)
            
            # Clean up deleted tracks
            deleted_track_ids = previous_track_ids - current_track_ids
            for track_id in deleted_track_ids:
                reid_gallery.remove_track(track_id)
            
            previous_track_ids = current_track_ids
        
        # Draw
        for track in tracks:
            if not track.is_confirmed():
                continue
            
            ltrb = track.to_ltrb()
            (x1, y1, x2, y2) = [int(v) for v in ltrb]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
            
            person_id = reid_gallery.get_person_id(track.track_id)
            display_id = person_id if person_id is not None else track.track_id
            
            # Ensure display_id is a valid integer for color calculation
            if display_id is None:
                display_id = 0
            
            # Color based on ID (for visual distinction)
            color = (
                int((int(display_id) * 50) % 255),
                int((int(display_id) * 100) % 255),
                int((int(display_id) * 150) % 255)
            )
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"ID: {display_id}", (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if video_writer:
            video_writer.write(frame)

        cv2.imshow("Robust Re-ID Tracker (Spatial Constraints)", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n⚠ Interrupted")
            break

except KeyboardInterrupt:
    print("\n⚠ Interrupted")

finally:
    print(f"\n--- Complete: {frame_count}/{total_frames} frames ---")
    cap.release()
    if video_writer:
        video_writer.release()
        print(f"✓ Saved: {OUTPUT_VIDEO_PATH}")
    cv2.destroyAllWindows()
    
    # Save gallery at exit
    print(f"Tracked {len(reid_gallery.gallery)} unique people")
    if len(reid_gallery.gallery) > 0:
        if reid_gallery.save():
            print(f"✓ Gallery saved to: {GALLERY_PATH}")
        else:
            print("⚠ Failed to save gallery")
    else:
        print("⚠ No people detected in video")
