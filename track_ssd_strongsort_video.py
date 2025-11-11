""" 
StrongSORT-style tracker with SSD MobileNet V2 detection - VIDEO VERSION
Uses enhanced Re-ID features and better association logic
"""
import torchreid
import torch
import cv2
import numpy as np
import os
from scipy.optimize import linear_sum_assignment
from collections import deque
import pickle
from datetime import datetime
try:
    from filterpy.kalman import KalmanFilter
except ImportError as e:
    print(f"Error: filterpy is not properly installed or incompatible with scipy version")
    print(f"Try: pip install 'scipy<1.13' --upgrade")
    print(f"Original error: {e}")
    exit(1)

# --- 1. CONFIGURATION ---
VIDEO_PATH = "videos/l42PMTDsHrhTdpgSHPuZmbX3Odv5FdFC4YFNjSCShV4.MP4"  # Input video file
OUTPUT_VIDEO_PATH = "videos/output/output_strongsort.mp4"  # Output video file (set to None to disable saving)
DETECTION_CONFIDENCE = 0.4  # SSD confidence threshold
DETECTION_SKIP = 2  # More frequent detection for better tracking
DETECTION_WIDTH = 512  # SSD MobileNet V2 native input size
DETECTION_HEIGHT = 512

# SSD MobileNet V2 model paths
MODEL_PATH = "ssd_mobilenet_v2_coco_2018_03_29/frozen_inference_graph.pb"
CONFIG_PATH = "ssd_mobilenet_v2_coco.pbtxt"

# StrongSORT parameters
MAX_AGE = 30  # Frames to keep track without detection (was 60, too long)
MIN_HITS = 2  # Minimum detections before confirming (was 5, WAY too high!)
IOU_THRESHOLD = 0.5  # IoU threshold for matching
REID_THRESHOLD = 0.25  # Cosine distance threshold for Re-ID (LOWER = stricter)
GALLERY_PATH = "strongsort_ssd_video_gallery.pkl"

# --- 2. SETUP DEVICE ---
print("Setting up device...")
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
print(f"Using device: {device}")

# --- 3. OSNet EMBEDDER ---
class OSNetEmbedder:
    def __init__(self, model_name='osnet_x0_5', device='cpu'):
        print("Loading OSNet model for Re-ID...")
        self.device = device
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
    
    def extract(self, crop):
        """Extract embedding from a single crop."""
        if crop.size == 0:
            return None
        
        # Resize to 256x128 (OSNet input size)
        img_resized = cv2.resize(crop, (128, 256))
        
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
        img_tensor = img_tensor.unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            features = self.model(img_tensor)
        
        return features.cpu().numpy()[0]

# --- 4. KALMAN FILTER FOR MOTION PREDICTION ---
class KalmanBoxTracker:
    """Kalman filter for tracking bounding boxes."""
    count = 0
    
    def __init__(self, bbox):
        """Initialize with [x1, y1, x2, y2]"""
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        
        # State: [x, y, s, r, vx, vy, vs] where s=area, r=aspect ratio
        self.kf.F = np.array([
            [1,0,0,0,1,0,0],
            [0,1,0,0,0,1,0],
            [0,0,1,0,0,0,1],
            [0,0,0,1,0,0,0],
            [0,0,0,0,1,0,0],
            [0,0,0,0,0,1,0],
            [0,0,0,0,0,0,1]
        ])
        
        self.kf.H = np.array([
            [1,0,0,0,0,0,0],
            [0,1,0,0,0,0,0],
            [0,0,1,0,0,0,0],
            [0,0,0,1,0,0,0]
        ])
        
        self.kf.R[2:,2:] *= 10.
        self.kf.P[4:,4:] *= 1000.
        self.kf.P *= 10.
        self.kf.Q[-1,-1] *= 0.01
        self.kf.Q[4:,4:] *= 0.01
        
        self.kf.x[:4] = self._convert_bbox_to_z(bbox)
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
    
    def _convert_bbox_to_z(self, bbox):
        """Convert [x1,y1,x2,y2] to [x,y,s,r]"""
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        x = bbox[0] + w/2.
        y = bbox[1] + h/2.
        s = w * h
        r = w / float(h) if h != 0 else 1
        return np.array([x, y, s, r]).reshape((4, 1))
    
    def _convert_x_to_bbox(self, x):
        """Convert [x,y,s,r] to [x1,y1,x2,y2]"""
        w = np.sqrt(x[2] * x[3])
        h = x[2] / w if w != 0 else 1
        return np.array([
            x[0] - w/2.,
            x[1] - h/2.,
            x[0] + w/2.,
            x[1] + h/2.
        ]).reshape((1, 4))
    
    def update(self, bbox):
        """Update with new detection [x1,y1,x2,y2]"""
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(self._convert_bbox_to_z(bbox))
    
    def predict(self):
        """Predict next state"""
        if self.kf.x[6] + self.kf.x[2] <= 0:
            self.kf.x[6] *= 0.0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        return self._convert_x_to_bbox(self.kf.x)[0]
    
    def get_state(self):
        """Get current bbox [x1,y1,x2,y2]"""
        return self._convert_x_to_bbox(self.kf.x)[0]

# --- 5. STRONGSORT TRACKER ---
class StrongSORT:
    """Enhanced tracker with strong Re-ID capabilities."""
    
    def __init__(self, embedder, max_age=30, min_hits=3, iou_threshold=0.3, 
                 reid_threshold=0.4, gallery_path=None):
        self.embedder = embedder
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.reid_threshold = reid_threshold
        self.trackers = []
        self.frame_count = 0
        self.next_id = 1
        
        # Enhanced Re-ID gallery
        self.gallery_path = gallery_path
        self.gallery = {}  # {track_id: {'embeddings': deque, 'last_seen': timestamp}}
        
        # Delete old gallery to start fresh
        if gallery_path and os.path.exists(gallery_path):
            try:
                os.remove(gallery_path)
                print(f"✓ Deleted old gallery file: {gallery_path}")
            except Exception as e:
                print(f"Warning: Could not delete old gallery: {e}")
    
    def load_gallery(self):
        """Load gallery from disk."""
        try:
            with open(self.gallery_path, 'rb') as f:
                data = pickle.load(f)
                self.gallery = data.get('gallery', {})
                self.next_id = data.get('next_id', 1)
            print(f"✓ Loaded {len(self.gallery)} tracks from gallery")
        except Exception as e:
            print(f"Warning: Could not load gallery: {e}")
    
    def save_gallery(self):
        """Save gallery to disk."""
        if self.gallery_path:
            try:
                data = {'gallery': self.gallery, 'next_id': self.next_id}
                with open(self.gallery_path, 'wb') as f:
                    pickle.dump(data, f)
            except Exception as e:
                print(f"Warning: Could not save gallery: {e}")
    
    def _iou(self, bbox1, bbox2):
        """Calculate IoU between two bboxes [x1,y1,x2,y2]"""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - inter
        
        return inter / union if union > 0 else 0
    
    def _cosine_distance(self, emb1, emb2):
        """Calculate cosine distance between embeddings."""
        if emb1 is None or emb2 is None:
            return 1.0
        # Ensure proper numpy arrays
        emb1 = np.asarray(emb1, dtype=np.float32)
        emb2 = np.asarray(emb2, dtype=np.float32)
        return 1 - (emb1 @ emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-8)
    
    def _match_embeddings(self, embedding, track_embeddings):
        """Match embedding against track's embedding history."""
        if embedding is None or len(track_embeddings) == 0:
            return 1.0
        
        distances = [self._cosine_distance(embedding, te) for te in track_embeddings]
        return min(distances)
    
    def _associate(self, detections, embeddings):
        """Associate detections with existing tracks using IoU + Re-ID."""
        if len(self.trackers) == 0:
            return [], list(range(len(detections))), []
        
        # Predict new locations
        predicted_bboxes = np.array([t.predict() for t in self.trackers])
        
        # Build cost matrix (IoU + Re-ID)
        iou_matrix = np.zeros((len(detections), len(self.trackers)))
        reid_matrix = np.zeros((len(detections), len(self.trackers)))
        
        for d, (det, emb) in enumerate(zip(detections, embeddings)):
            for t, tracker in enumerate(self.trackers):
                iou_matrix[d, t] = self._iou(det, predicted_bboxes[t])
                
                # Re-ID matching
                if hasattr(tracker, 'embeddings') and len(tracker.embeddings) > 0:
                    reid_matrix[d, t] = self._match_embeddings(emb, tracker.embeddings)
        
        # Combined cost: prioritize IoU, use Re-ID for ambiguous cases
        cost_matrix = (1 - iou_matrix) + 0.5 * reid_matrix
        
        # Hungarian algorithm
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        matched_indices = []
        unmatched_detections = list(range(len(detections)))
        unmatched_trackers = list(range(len(self.trackers)))
        
        for r, c in zip(row_ind, col_ind):
            if iou_matrix[r, c] < self.iou_threshold and reid_matrix[r, c] > self.reid_threshold:
                # Poor match - treat as unmatched
                continue
            matched_indices.append((r, c))
            if r in unmatched_detections:
                unmatched_detections.remove(r)
            if c in unmatched_trackers:
                unmatched_trackers.remove(c)
        
        return matched_indices, unmatched_detections, unmatched_trackers
    
    def update(self, detections, embeddings):
        """
        Update tracker with new detections.
        detections: list of [x1, y1, x2, y2]
        embeddings: list of embedding vectors
        """
        self.frame_count += 1
        
        # Associate detections with trackers
        matched, unmatched_dets, unmatched_trks = self._associate(detections, embeddings)
        
        # Update matched trackers
        for det_idx, trk_idx in matched:
            self.trackers[trk_idx].update(detections[det_idx])
            if embeddings[det_idx] is not None:
                if not hasattr(self.trackers[trk_idx], 'embeddings'):
                    self.trackers[trk_idx].embeddings = deque(maxlen=10)
                self.trackers[trk_idx].embeddings.append(embeddings[det_idx])
        
        # Create new trackers for unmatched detections
        for det_idx in unmatched_dets:
            trk = KalmanBoxTracker(detections[det_idx])
            trk.embeddings = deque(maxlen=10)
            if embeddings[det_idx] is not None:
                trk.embeddings.append(embeddings[det_idx])
            
            # Try to match against gallery
            if len(self.gallery) > 0 and embeddings[det_idx] is not None:
                best_match_id = None
                best_distance = float('inf')
                
                for gid, gdata in self.gallery.items():
                    dist = self._match_embeddings(embeddings[det_idx], gdata['embeddings'])
                    if dist < best_distance:
                        best_distance = dist
                        best_match_id = gid
                
                if best_distance < self.reid_threshold:
                    trk.id = best_match_id
                    print(f"✓ [Frame {self.frame_count}] Re-identified person: ID {best_match_id}")
                else:
                    trk.id = self.next_id
                    print(f"✓ [Frame {self.frame_count}] New person detected: ID {self.next_id}")
                    self.next_id += 1
            else:
                trk.id = self.next_id
                print(f"✓ [Frame {self.frame_count}] New person detected: ID {self.next_id}")
                self.next_id += 1
            
            self.trackers.append(trk)
        
        # Remove dead trackers and save to gallery
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            i -= 1
            if trk.time_since_update > self.max_age:
                # Save to gallery before removing
                if hasattr(trk, 'embeddings') and len(trk.embeddings) > 0:
                    self.gallery[trk.id] = {
                        'embeddings': list(trk.embeddings),
                        'last_seen': datetime.now()
                    }
                self.trackers.pop(i)
        
        # Return active tracks
        results = []
        for trk in self.trackers:
            if trk.time_since_update < 1 and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                bbox = trk.get_state()
                results.append({
                    'bbox': bbox,
                    'id': trk.id,
                    'hits': trk.hits
                })
        
        return results

# --- 6. SSD DETECTOR ---
def detect_people_ssd(frame, ssd_net, confidence_thresh):
    """Run SSD MobileNet V2 detection."""
    (h, w) = frame.shape[:2]
    
    # Create blob from image
    blob = cv2.dnn.blobFromImage(frame, size=(300, 300), swapRB=True, crop=False)
    ssd_net.setInput(blob)
    detections = ssd_net.forward()
    
    people_boxes = []
    
    # Process detections
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        
        if confidence > confidence_thresh:
            class_id = int(detections[0, 0, i, 1])
            # Class 1 is 'person' in COCO dataset for TensorFlow models
            if class_id == 1:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x1, y1, x2, y2) = box.astype("int")
                
                # Ensure box is valid
                if x2 > x1 and y2 > y1:
                    people_boxes.append([x1, y1, x2, y2])
    
    return people_boxes

# --- 7. MAIN EXECUTION ---

# Validate input video exists
if not os.path.exists(VIDEO_PATH):
    print(f"Error: Video file not found: {VIDEO_PATH}")
    print(f"Please ensure the video file exists at: {VIDEO_PATH}")
    exit()

print(f"Loading SSD MobileNet V2 detector...")
try:
    ssd_net = cv2.dnn.readNetFromTensorflow(MODEL_PATH, CONFIG_PATH)
    print("✓ SSD model loaded successfully")
except Exception as e:
    print(f"Error loading model: {e}")
    print("\nPlease ensure model files exist:")
    print(f"  - {MODEL_PATH}")
    print(f"  - {CONFIG_PATH}")
    exit()

embedder = OSNetEmbedder(device=device)
tracker = StrongSORT(
    embedder=embedder,
    max_age=MAX_AGE,
    min_hits=MIN_HITS,
    iou_threshold=IOU_THRESHOLD,
    reid_threshold=REID_THRESHOLD,
    gallery_path=GALLERY_PATH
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

print("\n--- Starting StrongSORT Tracker (SSD MobileNet V2) - VIDEO ---")
print("Press 'q' to quit early")
print(f"Gallery will be saved to: {GALLERY_PATH}\n")

frame_count = 0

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
            print(f"Processing: {frame_count}/{total_frames} frames ({progress:.1f}%) - {len(tracker.gallery)} people tracked")
        
        if frame_count % DETECTION_SKIP == 0:
            # Detect
            detections = detect_people_ssd(frame, ssd_net, DETECTION_CONFIDENCE)
            
            # Extract embeddings
            embeddings = []
            for bbox in detections:
                x1, y1, x2, y2 = [int(v) for v in bbox]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                
                if x2 > x1 and y2 > y1:
                    crop = frame[y1:y2, x1:x2]
                    emb = embedder.extract(crop)
                    embeddings.append(emb)
                else:
                    embeddings.append(None)
            
            # Update tracker
            tracks = tracker.update(detections, embeddings)
        else:
            # Just predict without detection
            tracks = []
            for trk in tracker.trackers:
                if trk.time_since_update < 1:
                    bbox = trk.get_state()
                    tracks.append({'bbox': bbox, 'id': trk.id, 'hits': trk.hits})
        
        # Draw bounding boxes
        for track in tracks:
            bbox = track['bbox']
            x1, y1, x2, y2 = [int(v) for v in bbox]
            
            # Ensure coordinates are within frame bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"Person: {track['id']}", (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Add frame counter to video
        cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Write frame to output video if enabled
        if video_writer:
            video_writer.write(frame)
        
        # Display the resulting frame (optional)
        cv2.imshow("StrongSORT Tracker (SSD) - Video", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n⚠ Interrupted by user")
            break

except KeyboardInterrupt:
    print("\n⚠ Interrupted by user")

finally:
    print("\n--- Processing Complete ---")
    print(f"Processed {frame_count}/{total_frames} frames")
    print("Saving gallery...")
    tracker.save_gallery()
    cap.release()
    if video_writer:
        video_writer.release()
        print(f"✓ Output video saved to: {OUTPUT_VIDEO_PATH}")
    cv2.destroyAllWindows()
    print(f"Tracking finished. Gallery saved with {len(tracker.gallery)} people")
