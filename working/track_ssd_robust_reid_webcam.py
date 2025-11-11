"""
Webcam-based enhanced Re-ID tracker with spatial constraints for real-time usage.
"""
import torchreid
import torch
import cv2
import numpy as np
import os
from deep_sort_realtime.deepsort_tracker import DeepSort
from datetime import datetime

# --- 1. CONFIGURATION ---
WEBCAM_INDEX = 1
OUTPUT_VIDEO_PATH = None  # e.g., "videos/output/webcam_output.mp4" to enable recording
DETECTION_CONFIDENCE = 0.55
DETECTION_SKIP = 1
DETECTION_WIDTH = 300
DETECTION_HEIGHT = 300

# SSD MobileNet V2 model paths
MODEL_PATH = "ssd_mobilenet_v2_coco_2018_03_29/frozen_inference_graph.pb"
CONFIG_PATH = "ssd_mobilenet_v2_coco.pbtxt"

# Enhanced Re-ID parameters for crowded scenes
GALLERY_PATH = "webcam_reid_gallery.pkl"
REID_THRESHOLD = 0.12
MIN_SPATIAL_DISTANCE = None  # Determined dynamically after first frame
MIN_EMBEDDING_QUALITY = 0.3
MAX_TRACK_AGE = 50
DEBUG_MODE = True  # Enable detection/tracking debug output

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

    def __init__(self, model_name='osnet_x1_0', device='cpu'):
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
        if crop.size == 0 or crop.shape[0] < 30 or crop.shape[1] < 15:
            return 0.0

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        blur_score = min(laplacian_var / 500.0, 1.0)

        size_score = min((crop.shape[0] * crop.shape[1]) / 10000.0, 1.0)

        quality = (blur_score * 0.6 + size_score * 0.4)
        return quality

    def __call__(self, crops):
        batch_tensor = []
        qualities = []

        for img_bgr in crops:
            quality = self.check_quality(img_bgr)
            qualities.append(quality)

            if quality < MIN_EMBEDDING_QUALITY:
                continue

            img_resized = cv2.resize(img_bgr, (128, 256))
            img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
            img_float = img_rgb.astype(np.float32) / 255.0
            img_normalized = (img_float - self.mean) / self.std
            img_transposed = img_normalized.transpose(2, 0, 1)
            img_tensor = torch.as_tensor(np.ascontiguousarray(img_transposed), dtype=torch.float32)
            batch_tensor.append(img_tensor)

        if len(batch_tensor) == 0:
            return [None] * len(crops), qualities

        batch = torch.stack(batch_tensor, dim=0).to(self.device)

        with torch.no_grad():
            features = self.model(batch)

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
    """Gallery with spatial constraints to prevent ID confusion."""

    def __init__(self, gallery_path, reid_threshold=0.12, min_spatial_distance=200):
        self.gallery_path = gallery_path
        self.reid_threshold = reid_threshold
        self.min_spatial_distance = min_spatial_distance
        self.gallery = {}
        self.next_person_id = 1
        self.track_to_person = {}
        self.track_positions = {}

        # Try to load existing gallery
        if os.path.exists(gallery_path):
            try:
                with open(gallery_path, 'rb') as f:
                    import pickle
                    data = pickle.load(f)
                    self.gallery = data.get('gallery', {})
                    # Convert lists back to numpy arrays
                    for person_id, person_data in self.gallery.items():
                        if 'embeddings' in person_data:
                            person_data['embeddings'] = [
                                np.array(emb) if emb is not None else None 
                                for emb in person_data['embeddings']
                            ]
                    self.next_person_id = data.get('next_person_id', 1)
                    print(f"✓ Loaded gallery with {len(self.gallery)} people")
            except Exception as e:
                print(f"⚠ Could not load gallery: {e}. Starting fresh.")
                pass

    def _calculate_distance(self, pos1, pos2):
        return np.sqrt((pos1[0] - pos2[0]) ** 2 + (pos1[1] - pos2[1]) ** 2)

    def _get_bbox_center(self, bbox):
        return ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)

    def match_embedding(self, embedding, position=None):
        if embedding is None or len(self.gallery) == 0:
            return None

        best_match_id = None
        best_distance = float('inf')

        embedding = np.asarray(embedding, dtype=np.float32)
        embedding_norm = embedding / (np.linalg.norm(embedding) + 1e-8)

        for person_id, data in self.gallery.items():
            if not data['embeddings']:
                continue

            if position is not None and 'last_position' in data:
                spatial_dist = self._calculate_distance(position, data['last_position'])
                if spatial_dist > self.min_spatial_distance:
                    continue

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
        if embedding is None:
            return None

        position = self._get_bbox_center(bbox)
        self.track_positions[track_id] = position

        if track_id in self.track_to_person:
            person_id = self.track_to_person[track_id]
            if person_id in self.gallery:
                if quality >= MIN_EMBEDDING_QUALITY:
                    self.gallery[person_id]['embeddings'].append(embedding)
                    if len(self.gallery[person_id]['embeddings']) > 20:
                        self.gallery[person_id]['embeddings'].pop(0)
                self.gallery[person_id]['last_position'] = position
                self.gallery[person_id]['last_seen'] = datetime.now()
            return person_id

        matched_person_id = self.match_embedding(embedding, position)

        if matched_person_id is not None:
            self.track_to_person[track_id] = matched_person_id
            if quality >= MIN_EMBEDDING_QUALITY:
                self.gallery[matched_person_id]['embeddings'].append(embedding)
            self.gallery[matched_person_id]['last_position'] = position
            self.gallery[matched_person_id]['last_seen'] = datetime.now()
            return matched_person_id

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
        self.track_to_person.pop(track_id, None)
        self.track_positions.pop(track_id, None)

    def get_person_id(self, track_id):
        return self.track_to_person.get(track_id, None)
    
    def save(self):
        """Save gallery to disk."""
        try:
            # Convert datetime objects and numpy arrays for serialization
            serializable_gallery = {}
            for person_id, data in self.gallery.items():
                serializable_gallery[person_id] = {
                    'embeddings': [emb.tolist() if emb is not None else None for emb in data['embeddings']],
                    'last_position': data['last_position'],
                    'last_seen': data['last_seen'].isoformat() if 'last_seen' in data else None
                }
            
            save_data = {
                'gallery': serializable_gallery,
                'next_person_id': self.next_person_id
            }
            
            with open(self.gallery_path, 'wb') as f:
                import pickle
                pickle.dump(save_data, f)
            return True
        except Exception as e:
            print(f"⚠ Failed to save gallery: {e}")
            return False

    def debug_status(self):
        """Print detailed gallery status."""
        print("\n=== Gallery Debug ===")
        print(f"Total persons: {len(self.gallery)}")
        print(f"Next person ID: {self.next_person_id}")
        print(f"Track mappings: {len(self.track_to_person)}")
        for person_id, data in self.gallery.items():
            num_embeddings = len(data.get('embeddings', []))
            print(f"  Person {person_id}: {num_embeddings} embeddings")
        print("==================\n")

# --- 5. SSD DETECTOR ---
def detect_people_ssd(frame, ssd_net, confidence_thresh):
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, size=(300, 300), swapRB=True, crop=False)
    ssd_net.setInput(blob)
    detections = ssd_net.forward()

    formatted_detections = []

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence > confidence_thresh:
            class_id = int(detections[0, 0, i, 1])
            if class_id == 1:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x1, y1, x2, y2) = box.astype("int")
                tlwh = [x1, y1, x2 - x1, y2 - y1]

                if tlwh[2] > 0 and tlwh[3] > 0:
                    formatted_detections.append((tlwh, float(confidence), "person"))

    return formatted_detections

def extract_embeddings_with_quality(detections, frame, embedder):
    crops = []
    for detection in detections:
        tlwh, *_ = detection
        x, y, w, h = [int(v) for v in tlwh]
        x = max(0, x)
        y = max(0, y)
        w = min(w, frame.shape[1] - x)
        h = min(h, frame.shape[0] - y)

        if w > 0 and h > 0:
            crop = frame[y:y + h, x:x + w]
            crops.append(crop if crop.size > 0 else np.zeros((30, 15, 3), dtype=np.uint8))
        else:
            crops.append(np.zeros((30, 15, 3), dtype=np.uint8))

    embeddings, qualities = embedder(crops)
    return embeddings, qualities

# --- 6. MAIN EXECUTION ---
print("Loading SSD MobileNet V2 detector...")
try:
    ssd_net = cv2.dnn.readNetFromTensorflow(MODEL_PATH, CONFIG_PATH)
    print("✓ SSD model loaded successfully")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

embedder = EnhancedOSNetEmbedder(model_name='osnet_x1_0', device=device)

tracker = DeepSort(
    max_age=MAX_TRACK_AGE,
    n_init=3,  # Lower for faster confirmation (was 5)
    nms_max_overlap=0.15,
    max_iou_distance=0.7,
    max_cosine_distance=0.20,
    nn_budget=200,
    embedder=None,
    embedder_gpu=False
)

print(f"Opening webcam index {WEBCAM_INDEX}...")
cap = cv2.VideoCapture(WEBCAM_INDEX)
if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

reported_fps = cap.get(cv2.CAP_PROP_FPS)
fps = int(reported_fps) if reported_fps and reported_fps > 1 else 30
print(f"✓ Webcam opened with target FPS: {fps}")

dynamic_spatial_distance = None
reid_gallery = None
video_writer = None

frame_count = 0
tracks = []
previous_track_ids = set()

print("\n--- Real-time Enhanced Tracker (Webcam) ---")
print(f"Re-ID Threshold: {REID_THRESHOLD} (very strict)")
print(f"Detection Confidence: {DETECTION_CONFIDENCE}")
print(f"Quality Threshold: {MIN_EMBEDDING_QUALITY}")
print("Press 'q' to quit\n")

embeddings = []
qualities = []

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("\n⚠ Failed to grab frame. Exiting...")
            break

        frame_count += 1

        if dynamic_spatial_distance is None:
            frame_height, frame_width = frame.shape[:2]
            dynamic_spatial_distance = int(min(frame_width, frame_height) * 0.2)
            print(f"✓ Dynamic spatial distance: {dynamic_spatial_distance}px")

            reid_gallery = SpatialAwareReIDGallery(
                GALLERY_PATH,
                reid_threshold=REID_THRESHOLD,
                min_spatial_distance=dynamic_spatial_distance
            )

            if OUTPUT_VIDEO_PATH:
                os.makedirs(os.path.dirname(OUTPUT_VIDEO_PATH), exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                video_writer = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (frame_width, frame_height))
                print(f"✓ Recording to: {OUTPUT_VIDEO_PATH}")

        if frame_count % 30 == 0 and reid_gallery is not None:
            print(f"Frames: {frame_count} | Gallery: {len(reid_gallery.gallery)} IDs | Tracks: {len(tracks)}")
            # Save gallery periodically
            if len(reid_gallery.gallery) > 0:
                saved = reid_gallery.save()
                if DEBUG_MODE:
                    print(f"  → Gallery saved: {saved}")

        if frame_count % DETECTION_SKIP == 0:
            original_height, original_width = frame.shape[:2]
            frame_resized = cv2.resize(frame, (DETECTION_WIDTH, DETECTION_HEIGHT))
            detections = detect_people_ssd(frame_resized, ssd_net, DETECTION_CONFIDENCE)
            
            if DEBUG_MODE and frame_count % 30 == 0:
                print(f"  → Detections: {len(detections)}")

            # Scale detections back to original frame size
            scale_x = original_width / DETECTION_WIDTH
            scale_y = original_height / DETECTION_HEIGHT
            scaled_detections = []
            for det in detections:
                tlwh, conf, cls = det
                scaled_tlwh = [
                    tlwh[0] * scale_x,
                    tlwh[1] * scale_y,
                    tlwh[2] * scale_x,
                    tlwh[3] * scale_y
                ]
                scaled_detections.append((scaled_tlwh, conf, cls))
            detections = scaled_detections

            # Extract embeddings
            embeddings, qualities = extract_embeddings_with_quality(detections, frame, embedder)
            
            if DEBUG_MODE and frame_count % 30 == 0 and len(embeddings) > 0:
                good_embeddings = sum(1 for e in embeddings if e is not None)
                print(f"  → Embeddings: {good_embeddings}/{len(embeddings)} good quality")

        else:
            # No new detections this frame
            detections = []
            embeddings = []
            qualities = []

        # UPDATE TRACKS
        tracks = tracker.update_tracks(detections, frame=frame, embeds=embeddings)

        # PROCESS TRACKS FOR RE-ID (simple approach)
        current_track_ids = set()
        confirmed_count = 0
        tentative_count = 0

        if len(embeddings) > 0 and len(detections) > 0:  # Only process when we have new embeddings and detections
            # Match tracks to detections by position
            track_to_det = {}
            for track in tracks:
                track_id = track.track_id
                is_confirmed = track.is_confirmed()
                
                if is_confirmed:
                    confirmed_count += 1
                    current_track_ids.add(track_id)
                else:
                    tentative_count += 1
                
                # Get track center
                track_bbox = track.to_ltrb()
                track_center = ((track_bbox[0] + track_bbox[2]) / 2, (track_bbox[1] + track_bbox[3]) / 2)
                
                # Find closest detection
                min_dist = float('inf')
                best_det_idx = None
                for i, det in enumerate(detections):
                    det_tlwh = det[0]
                    det_center = (det_tlwh[0] + det_tlwh[2]/2, det_tlwh[1] + det_tlwh[3]/2)
                    dist = np.sqrt((track_center[0] - det_center[0])**2 + (track_center[1] - det_center[1])**2)
                    if dist < min_dist and dist < 50:  # Within 50 pixels
                        min_dist = dist
                        best_det_idx = i
                
                if best_det_idx is not None and best_det_idx < len(embeddings) and embeddings[best_det_idx] is not None:
                    track_to_det[track_id] = best_det_idx
                    embedding = embeddings[best_det_idx]
                    quality = qualities[best_det_idx] if best_det_idx < len(qualities) else 0.0
                    
                    # Add to gallery
                    if reid_gallery is not None:
                        person_id = reid_gallery.add_or_update_track(
                            track_id, embedding, track_bbox, quality
                        )
                        
                        if DEBUG_MODE and frame_count % 30 == 0:
                            print(f"   Track {track_id} → Person {person_id} (Q:{quality:.2f})")
                else:
                    if DEBUG_MODE and frame_count % 30 == 0:
                        print(f"   Track {track_id}: No matching detection")
        else:
            # No embeddings or detections this frame, just count tracks
            for track in tracks:
                if track.is_confirmed():
                    confirmed_count += 1
                    current_track_ids.add(track.track_id)
                else:
                    tentative_count += 1

        if DEBUG_MODE and frame_count % 30 == 0:
            print(f"  → Tracks: {confirmed_count} confirmed, {tentative_count} tentative")

        # Periodic gallery debug
        if frame_count % 300 == 0 and reid_gallery is not None:
            reid_gallery.debug_status()

        # REMOVE DELETED TRACKS
        deleted_track_ids = previous_track_ids - current_track_ids
        for track_id in deleted_track_ids:
            if reid_gallery is not None:
                reid_gallery.remove_track(track_id)

        previous_track_ids = current_track_ids

        for track in tracks:
            if not track.is_confirmed():
                continue

            ltrb = track.to_ltrb()
            (x1, y1, x2, y2) = [int(v) for v in ltrb]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)

            person_id = reid_gallery.get_person_id(track.track_id) if reid_gallery is not None else None
            display_id = person_id if person_id is not None else track.track_id

            if display_id is None:
                display_id = 0

            color = (
                int((int(display_id) * 50) % 255),
                int((int(display_id) * 100) % 255),
                int((int(display_id) * 150) % 255)
            )

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"ID: {display_id}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.putText(frame, f"Frames: {frame_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if video_writer:
            video_writer.write(frame)

        cv2.imshow("Webcam Robust Re-ID Tracker", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n⚠ Interrupted by user")
            break

except KeyboardInterrupt:
    print("\n⚠ Interrupted by user")

finally:
    print(f"\n--- Session Complete: {frame_count} frames ---")
    cap.release()
    if video_writer:
        video_writer.release()
        print(f"✓ Recording saved: {OUTPUT_VIDEO_PATH}")
    cv2.destroyAllWindows()
    
    # Save gallery at exit
    if reid_gallery is not None:
        print(f"Tracked {len(reid_gallery.gallery)} unique people")
        if len(reid_gallery.gallery) > 0:
            if reid_gallery.save():
                print(f"✓ Gallery saved to: {GALLERY_PATH}")
            else:
                print(f"⚠ Failed to save gallery")
        else:
            print("⚠ No people detected during session")
