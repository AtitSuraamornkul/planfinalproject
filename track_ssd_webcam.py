import torchreid
import torch
import cv2
import numpy as np
import os
from PIL import Image
from deep_sort_realtime.deepsort_tracker import DeepSort

# --- 1. CONFIGURATION ---
WEBCAM_ID = 1  # 0 for default webcam, 1 for external camera, etc.
DETECTION_CONFIDENCE = 0.5  # SSD confidence threshold (0.3-0.6 recommended)
DETECTION_SKIP = 3  # Run detection every N frames (3-5 recommended), DeepSORT tracks in between
DETECTION_WIDTH = 300  # SSD MobileNet V2 native input size
DETECTION_HEIGHT = 300  # SSD MobileNet V2 native input size

# SSD MobileNet V2 model paths
MODEL_PATH = "ssd_mobilenet_v2_coco_2018_03_29/frozen_inference_graph.pb"
CONFIG_PATH = "ssd_mobilenet_v2_coco.pbtxt"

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

# --- 5. RE-ID GALLERY FOR PERSISTENT MEMORY ---
class ReIDGallery:
    """
    Stores embeddings of people who left the frame to reassign IDs when they return.
    """
    def __init__(self, max_cosine_distance=0.3, max_gallery_size=50):
        self.gallery = {}  # {track_id: [embeddings]}
        self.max_cosine_distance = max_cosine_distance
        self.max_gallery_size = max_gallery_size
    
    def add_track(self, track_id, embeddings):
        """Add a deleted track's embeddings to the gallery."""
        if len(embeddings) > 0:
            self.gallery[track_id] = embeddings[-5:]  # Keep last 5 embeddings
            
            # Limit gallery size
            if len(self.gallery) > self.max_gallery_size:
                # Remove oldest entry
                oldest_id = min(self.gallery.keys())
                del self.gallery[oldest_id]
    
    def match_embedding(self, embedding):
        """
        Try to match an embedding against the gallery.
        Returns track_id if match found, None otherwise.
        """
        if embedding is None:
            return None
        
        best_match_id = None
        best_distance = float('inf')
        
        for track_id, stored_embeddings in self.gallery.items():
            for stored_emb in stored_embeddings:
                # Compute cosine distance
                distance = 1 - np.dot(embedding, stored_emb) / (
                    np.linalg.norm(embedding) * np.linalg.norm(stored_emb)
                )
                
                if distance < best_distance:
                    best_distance = distance
                    best_match_id = track_id
        
        if best_distance < self.max_cosine_distance:
            return best_match_id
        return None
    
    def remove_track(self, track_id):
        """Remove a track from the gallery when its ID is reused."""
        if track_id in self.gallery:
            del self.gallery[track_id]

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

# Load SSD MobileNet V2 Detector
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

# Initialize the OSNet Embedder
osnet_embedder = OSNetEmbedder(device=device)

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

print("\n--- Starting Real-Time Tracker ---")
print("Tracking all detected people with SSD MobileNet V2. Press 'q' to quit.")
print(f"Detection runs every {DETECTION_SKIP} frames for improved performance.")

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
    cv2.imshow("SSD MobileNet V2 + DeepSORT + OSNet Tracker (Webcam)", frame)

    # Press 'q' to quit (1ms wait for responsiveness)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- 7. CLEANUP ---
cap.release()
cv2.destroyAllWindows()
print("Tracking finished.")
