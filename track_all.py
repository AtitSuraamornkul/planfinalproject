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
VIDEO_PATH = "ScreenRecording_10-22-2025 2-18-22 AM_1.mp4" # <--- !!! UPDATE THIS
SSD_PROTOTXT_PATH = "MobileNetSSD_deploy.prototxt"
SSD_MODEL_PATH = "MobileNetSSD_deploy.caffemodel"
DETECTION_CONFIDENCE = 0.6  # Lowered for more detections (reduces flickering)
FRAME_SKIP = 1  # Process all frames for better tracking continuity (1 = all frames)
DETECTION_WIDTH = 416  # Resize frame to this width for detection (faster processing)
DETECTION_HEIGHT = 416  # Resize frame to this height for detection (faster processing)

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

# Load SSD Detector
print("Loading SSD-MobileNet detector...")
ssd_net = cv2.dnn.readNetFromCaffe(SSD_PROTOTXT_PATH, SSD_MODEL_PATH)

# Initialize the OSNet Embedder
osnet_embedder = OSNetEmbedder(device=device)

# Initialize DeepSort with robust Re-ID parameters
tracker = DeepSort(
    max_age=120,                  # Keep tracks alive longer during occlusions (90 frames ~ 3 seconds at 30fps)
    n_init=3,                    # Detections needed before confirming (balanced: not too strict, not too loose)
    nms_max_overlap=0.7,         # Non-max suppression threshold
    max_iou_distance=0.7,        # Max IoU distance for matching (higher = more lenient)
    max_cosine_distance=0.4,     # Embedding similarity threshold (lower = stricter, 0.2-0.4 recommended)
    nn_budget=100,               # Keep more embeddings per track for better Re-ID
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

print("\n--- Starting Tracker ---")
print("Tracking all detected people. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Video ended.")
        break
    
    frame_count += 1
    
    # Skip frames for faster playback
    if frame_count % FRAME_SKIP != 0:
        cv2.imshow("DeepSORT + OSNet Tracker", frame)
        if cv2.waitKey(delay) & 0xFF == ord('q'):
            break
        continue
    
    # 1. Resize frame for faster detection
    frame_resized = cv2.resize(frame, (DETECTION_WIDTH, DETECTION_HEIGHT))
    detections = detect_people_ssd(frame_resized, ssd_net, DETECTION_CONFIDENCE)
    
    # 2. Scale bounding boxes back to original frame size
    scale_x = frame.shape[1] / DETECTION_WIDTH
    scale_y = frame.shape[0] / DETECTION_HEIGHT
    for det in detections:
        det[0][0] *= scale_x  # x
        det[0][1] *= scale_y  # y
        det[0][2] *= scale_x  # width
        det[0][3] *= scale_y  # height
    
    # 3. Extract embeddings from ORIGINAL frame (better quality)
    embeddings = extract_embeddings_from_detections(detections, frame, osnet_embedder)
    
    # 4. Update the tracker
    tracks = tracker.update_tracks(detections, frame=frame, embeds=embeddings)
    
    # 5. Draw all tracked people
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
    cv2.imshow("DeepSORT + OSNet Tracker", frame)

    if cv2.waitKey(delay) & 0xFF == ord('q'):
        break

# --- 8. CLEANUP ---
cap.release()
cv2.destroyAllWindows()
print("Tracking finished.")
