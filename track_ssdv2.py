import cv2
import numpy as np

# --- 1. CONFIGURATION ---
VIDEO_PATH = "ScreenRecording_10-22-2025 2-18-22 AM_1.mp4"
DETECTION_CONFIDENCE = 0.5  # Confidence threshold for SSD detector
DETECTION_WIDTH = 300  # SSD MobileNet V2 native input size
DETECTION_HEIGHT = 300  # SSD MobileNet V2 native input size
DISPLAY_WIDTH = 960  # Display resolution (lower = faster rendering)
DISPLAY_HEIGHT = 540

# SSD MobileNet V2 model paths
MODEL_PATH = "ssd_mobilenet_v2_coco_2018_03_29/frozen_inference_graph.pb"
CONFIG_PATH = "ssd_mobilenet_v2_coco.pbtxt"

print("--- SSD MobileNet V2 People Detector ---")
print("\nNote: You need to download the model files:")
print("1. Download from: http://download.tensorflow.org/models/object_detection/ssd_mobilenet_v2_coco_2018_03_29.tar.gz")
print("2. Extract frozen_inference_graph.pb")
print("3. Download config: https://raw.githubusercontent.com/opencv/opencv_extra/master/testdata/dnn/ssd_mobilenet_v2_coco_2018_03_29.pbtxt")
print()

# --- 2. SETUP ---
print("Loading SSD MobileNet V2...")
try:
    ssd_net = cv2.dnn.readNetFromTensorflow(MODEL_PATH, CONFIG_PATH)
    print("✓ Model loaded successfully")
except Exception as e:
    print(f"Error loading model: {e}")
    print("\nPlease download the model files as instructed above.")
    exit()


# --- 3. DETECTION FUNCTION ---
def detect_people_ssd(frame, ssd_net, confidence_thresh):
    """
    Runs SSD MobileNet V2 on a frame and returns person detections.
    Returns list of bounding boxes: [(x1, y1, x2, y2, confidence), ...]
    """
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
                    people_boxes.append((x1, y1, x2, y2, float(confidence)))
    
    return people_boxes

# --- 4. MAIN LOOP ---
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print(f"Error: Could not open video file {VIDEO_PATH}")
    exit()

fps = cap.get(cv2.CAP_PROP_FPS)
delay = int(1000 / fps) if fps > 0 else 30

print("\n--- Starting Detection ---")
print("Detecting people in video. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Video ended.")
        break
    
    # Detect people in current frame
    detections = detect_people_ssd(frame, ssd_net, DETECTION_CONFIDENCE)
    
    # Draw detected people
    for (x1, y1, x2, y2, confidence) in detections:
        # Ensure coordinates are within frame bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        
        # Draw bounding box and confidence
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"Person: {confidence:.2f}", (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    # Display frame at reduced resolution for better performance
    display_frame = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))
    cv2.imshow("SSD MobileNet V2 People Detection", display_frame)
    
    if cv2.waitKey(delay) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("Detection finished.")
