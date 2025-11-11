import torchreid
import torch
import cv2
import numpy as np
import os
import urllib.request
from PIL import Image
from deep_sort_realtime.deepsort_tracker import DeepSort
from sklearn.metrics.pairwise import cosine_similarity

# --- 1. CONFIGURATION ---
VIDEO_PATH = "ScreenRecording_10-22-2025 1-41-37 AM_1.mp4" # <--- !!! UPDATE THIS
SSD_PROTOTXT_PATH = "MobileNetSSD_deploy.prototxt"
SSD_MODEL_PATH = "MobileNetSSD_deploy.caffemodel"
DETECTION_CONFIDENCE = 0.6 # Confidence for SSD detector
REID_SIMILARITY_THRESHOLD = 0.8  # Cosine similarity threshold for re-identification (0.5-0.7 recommended)
FRAME_SKIP = 2  # Process every Nth frame (1 = process all, 2 = every other frame, 3 = every 3rd frame)

# --- 2. AUTO-DOWNLOAD SSD MODEL FILES ---
def download_ssd_model():
    """Downloads SSD MobileNet model files if they don't exist."""
    base_url = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/"
    
    files = {
        SSD_PROTOTXT_PATH: base_url + "MobileNetSSD_deploy.prototxt",
        SSD_MODEL_PATH: "https://github.com/chuanqi305/MobileNet-SSD/raw/master/MobileNetSSD_deploy.caffemodel"
    }
    
    for file_path, url in files.items():
        if not os.path.exists(file_path):
            print(f"Downloading {file_path}...")
            try:
                urllib.request.urlretrieve(url, file_path)
                print(f"✓ Downloaded {file_path}")
            except Exception as e:
                print(f"✗ Failed to download {file_path}: {e}")
                print(f"Please manually download from: {url}")
                return False
        else:
            print(f"✓ Found {file_path}")
    return True

print("Checking SSD model files...")
if not download_ssd_model():
    print("Error: Could not download SSD model files. Exiting.")
    exit()

# --- 3. SETUP HARDWARE DEVICE (MacBook) ---
print("Setting up device...")
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
print(f"Using device: {device}")

# --- 4. HELPER CLASS: OSNet Embedder ---
# This is the "glue" that connects OSNet to DeepSORT.
# DeepSORT will call this class internally to get fingerprints.

class OSNetEmbedder:
    """
    A custom embedder class for deep-sort-realtime that uses torchreid's
    OSNet model to generate feature embeddings (fingerprints).
    """
    def __init__(self, model_name='osnet_x1_0', device='cpu'):
        print("Loading OSNet model for Re-ID (this may download weights)...")
        self.device = device
        
        # Load the OSNet model
        self.model = torchreid.models.build_model(
            name=model_name,
            num_classes=1,  # Not used for feature extraction
            pretrained=True
        )
        self.model.eval()
        self.model.to(self.device)
        
        # Get the standard image transformations
        # build_transforms returns (train_transform, test_transform) tuple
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
        
        # Return features as a simple NumPy array
        return features.cpu().numpy()

    def _preprocess(self, crops):
        """Converts a list of OpenCV BGR crops to a PyTorch tensor batch."""
        batch_tensors = []
        for img_bgr in crops:
            # Convert BGR to RGB
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            # Convert numpy array to PIL Image (required by torchvision transforms)
            img_pil = Image.fromarray(img_rgb)
            # Apply transforms
            img_tensor = self.transforms(img_pil)
            batch_tensors.append(img_tensor)
        
        # Stack all tensors into a single batch
        batch_tensor = torch.stack(batch_tensors, dim=0).to(self.device)
        return batch_tensor

# --- 5. HELPER FUNCTION: SSD Detector ---
def detect_people_ssd(frame, ssd_net, confidence_thresh):
    """
    Runs SSD-MobileNet on a frame and returns a list of detections
    in the format DeepSORT expects: [([x,y,w,h], confidence, class_name)]
    """
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5)
    
    ssd_net.setInput(blob)
    detections = ssd_net.forward()
    
    formatted_detections = []
    
    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        
        if confidence > confidence_thresh:
            class_id = int(detections[0, 0, i, 1])
            # Class 15 is 'person' in the COCO dataset
            if class_id == 15:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x1, y1, x2, y2) = box.astype("int")
                
                # Format for DeepSORT: ([x,y,w,h], conf, class)
                tlwh = [x1, y1, x2 - x1, y2 - y1]
                conf = float(confidence)
                
                # Ensure box is valid
                if tlwh[2] > 0 and tlwh[3] > 0:
                    formatted_detections.append((tlwh, conf, "person"))
                    
    return formatted_detections

# --- 6. HELPER FUNCTION: Extract Embedding for a Crop ---
def extract_embedding(crop, embedder):
    """Extract a single embedding from a cropped image."""
    embedding = embedder([crop])  # Pass as list with one item
    return embedding[0]  # Return the single embedding vector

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

# Load SSD Detector
print("Loading SSD-MobileNet detector...")
ssd_net = cv2.dnn.readNetFromCaffe(SSD_PROTOTXT_PATH, SSD_MODEL_PATH)

# Initialize the OSNet Embedder
# This is the key: we pass our custom embedder to DeepSort
osnet_embedder = OSNetEmbedder(device=device)

# Initialize DeepSort
# Use DeepSort without built-in embedder (embedder=None)
# We'll handle Re-ID embeddings manually with our OSNetEmbedder
tracker = DeepSort(
    max_age=30,             # Max frames to keep a track alive without new detection
    n_init=1,               # Min detections to start a new track (1 = immediate confirmation)
    embedder=None,          # No built-in embedder - we handle Re-ID manually
    embedder_gpu=False      # Not using built-in embedder
)

# Open video file
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"Error: Could not open video file {VIDEO_PATH}")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
delay = int(1000 / fps) if fps > 0 else 30

frame_count = 0
target_track_id = None
target_embedding = None  # Store the target's feature embedding for re-ID
EMBEDDING_HISTORY_SIZE = 5  # Keep last N embeddings for robustness
target_embedding_gallery = []  # Gallery of target embeddings

print("\n--- Starting Tracker ---")
print("First frame will pop up. Select your target.")
print("Press ENTER to confirm, or 'c' to cancel.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Video ended.")
        break
    
    frame_count += 1
    
    # Skip frames for faster playback (except during target registration)
    if target_track_id is not None and frame_count % FRAME_SKIP != 0:
        cv2.imshow("DeepSORT + OSNet Tracker", frame)
        if cv2.waitKey(delay) & 0xFF == ord('q'):
            break
        continue

    # --- PHASE 1: TARGET REGISTRATION (On first frame) ---
    if target_track_id is None:
        # 1. Let user select the target
        roi = cv2.selectROI("Select Target", frame, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow("Select Target")
        (x_roi, y_roi, w_roi, h_roi) = [int(v) for v in roi]
        if w_roi == 0 or h_roi == 0:
            print("No target selected. Exiting.")
            break
        
        print("Target selected. Finding initial track ID...")
        
        # 2. Detect all people in this first frame
        detections = detect_people_ssd(frame, ssd_net, DETECTION_CONFIDENCE)
        
        # 3. Extract embeddings for all detections
        embeddings = extract_embeddings_from_detections(detections, frame, osnet_embedder)
        
        # 4. Feed detections to DeepSORT to get initial tracks
        tracks = tracker.update_tracks(detections, frame=frame, embeds=embeddings)
        
        # 5. Find which track_id corresponds to our selected ROI
        best_iou = 0
        
        for track in tracks:
            if not track.is_confirmed():
                continue
            
            ltrb = track.to_ltrb() # Get box as [x1, y1, x2, y2]
            
            # Calculate Intersection over Union (IoU)
            x1_inter = max(x_roi, ltrb[0])
            y1_inter = max(y_roi, ltrb[1])
            x2_inter = min(x_roi + w_roi, ltrb[2])
            y2_inter = min(y_roi + h_roi, ltrb[3])
            
            inter_area = max(0, x2_inter - x1_inter) * max(0, y2_inter - y1_inter)
            roi_area = w_roi * h_roi
            track_area = (ltrb[2] - ltrb[0]) * (ltrb[3] - ltrb[1])
            iou = inter_area / float(roi_area + track_area - inter_area)
            
            if iou > best_iou:
                best_iou = iou
                target_track_id = track.track_id
        
        if target_track_id is None:
            print("Could not find a confirmed track for the selected ROI. Please try again.")
            # We will just re-run this registration phase on the next frame
        else:
            # Extract and store the target's embedding
            crop = frame[y_roi:y_roi+h_roi, x_roi:x_roi+w_roi]
            target_embedding = extract_embedding(crop, osnet_embedder)
            target_embedding_gallery.append(target_embedding)
            print(f"*** Target locked! Following Track ID: {target_track_id} ***")
            print(f"✓ Stored target embedding (shape: {target_embedding.shape})")
            print("Press 'q' to quit.")
        
        continue # Skip to the next frame

    # --- PHASE 2: CONTINUOUS TRACKING ---
    
    # 1. Get all 'person' detections from SSD
    detections = detect_people_ssd(frame, ssd_net, DETECTION_CONFIDENCE)
    
    # 2. Extract embeddings for all detections
    embeddings = extract_embeddings_from_detections(detections, frame, osnet_embedder)
    
    # 3. Update the tracker
    # DeepSORT does all the work:
    # - Predicts new positions (Kalman Filter)
    # - Matches new detections to old tracks
    # - Uses our pre-computed embeddings for matching
    tracks = tracker.update_tracks(detections, frame=frame, embeds=embeddings)
    
    # 4. Draw the results with Re-ID matching
    target_found = False
    best_similarity = 0
    best_match_track = None
    
    for track in tracks:
        # Skip tracks that are not yet confirmed
        if not track.is_confirmed():
            continue
            
        ltrb = track.to_ltrb() # Get box as [x1, y1, x2, y2]
        (x1, y1, x2, y2) = [int(v) for v in ltrb]
        
        # Ensure coordinates are within frame bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        
        is_target = False
        similarity_score = 0
        
        # Check if this is our target (by track_id first, then by embedding)
        if track.track_id == target_track_id:
            is_target = True
            target_found = True
            
            # Update embedding gallery with current appearance
            crop = frame[y1:y2, x1:x2]
            if crop.size > 0:
                current_embedding = extract_embedding(crop, osnet_embedder)
                target_embedding_gallery.append(current_embedding)
                # Keep only recent embeddings
                if len(target_embedding_gallery) > EMBEDDING_HISTORY_SIZE:
                    target_embedding_gallery.pop(0)
        else:
            # Not the tracked ID - check if it matches by appearance (Re-ID)
            crop = frame[y1:y2, x1:x2]
            if crop.size > 0 and len(target_embedding_gallery) > 0:
                current_embedding = extract_embedding(crop, osnet_embedder)
                
                # Compare against all embeddings in gallery
                similarities = []
                for ref_embedding in target_embedding_gallery:
                    sim = cosine_similarity(
                        current_embedding.reshape(1, -1),
                        ref_embedding.reshape(1, -1)
                    )[0][0]
                    similarities.append(sim)
                
                max_similarity = max(similarities)
                similarity_score = max_similarity
                
                # If similarity is high enough, this is our target!
                if max_similarity > REID_SIMILARITY_THRESHOLD:
                    if max_similarity > best_similarity:
                        best_similarity = max_similarity
                        best_match_track = track
        
        # Draw bounding boxes
        if is_target:
            # Confirmed target by track_id
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(frame, f"TARGET: {track.track_id}", (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        elif similarity_score > 0:
            # Show similarity score for potential matches
            color = (0, 255, 255) if similarity_score > REID_SIMILARITY_THRESHOLD else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"ID:{track.track_id} sim:{similarity_score:.2f}", (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        else:
            # Other person
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, f"ID: {track.track_id}", (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    
    # If target not found by track_id, but found by Re-ID, update track_id
    if not target_found and best_match_track is not None:
        old_id = target_track_id
        target_track_id = best_match_track.track_id
        print(f"🔄 Re-ID: Target reappeared! Updated track ID: {old_id} → {target_track_id} (similarity: {best_similarity:.3f})")
        
        # Draw the re-identified target
        ltrb = best_match_track.to_ltrb()
        (x1, y1, x2, y2) = [int(v) for v in ltrb]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(frame, f"TARGET (Re-ID): {target_track_id}", (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Display the resulting frame
    cv2.imshow("DeepSORT + OSNet Tracker", frame)

    if cv2.waitKey(delay) & 0xFF == ord('q'):
        break

# --- 8. CLEANUP ---
cap.release()
cv2.destroyAllWindows()
print("Tracking finished.")