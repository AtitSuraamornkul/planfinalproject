# Persistent Re-ID Tracking Solutions

This folder contains **3 enhanced tracking solutions** that remember people even after they leave and re-enter the frame.

---

## 📁 Available Trackers

### 1. **Persistent Re-ID with DeepSORT** ⭐ Easiest to Use

**Files:**
- `track_ssd_webcam_persistent.py` (SSD MobileNet V2)
- `track_yolo_webcam_persistent.py` (YOLOv8)

**Features:**
- ✅ Saves embeddings to disk (`reid_gallery.pkl`)
- ✅ Remembers people across sessions (even after restart)
- ✅ Automatic ID restoration when person returns
- ✅ Gallery size limit (100 people max)
- ✅ Works with your existing DeepSORT setup

**How It Works:**
1. When person detected → Extract OSNet embedding
2. Compare against saved gallery
3. If match found → Restore previous ID
4. If new person → Assign new ID and save to gallery
5. On exit → Save gallery to disk

**Run:**
```bash
python track_yolo_webcam_persistent.py
# or
python track_ssd_webcam_persistent.py
```

**Configuration:**
```python
REID_THRESHOLD = 0.25  # Lower = stricter matching (0.2-0.3 recommended)
GALLERY_PATH = "reid_gallery.pkl"  # Where embeddings are saved
```

---

### 2. **StrongSORT Implementation** 🚀 Best Performance

**File:** `track_yolo_strongsort.py`

**Features:**
- ✅ Enhanced Re-ID with Kalman filter motion prediction
- ✅ Better association using IoU + appearance features
- ✅ Persistent gallery with disk storage
- ✅ More robust to occlusions
- ✅ State-of-the-art tracking performance

**Advantages over DeepSORT:**
- Better handles fast motion
- More accurate Re-ID matching
- Combines motion + appearance more effectively
- Fewer ID switches

**Run:**
```bash
python track_yolo_strongsort.py
```

**Note:** Requires `filterpy` for Kalman filtering:
```bash
pip install filterpy
```

---

## 🔧 Key Parameters

### Re-ID Threshold
Controls how strict the matching is:
- **0.20-0.25**: Very strict (fewer false matches, may miss some re-entries)
- **0.25-0.30**: Balanced (recommended)
- **0.30-0.40**: Lenient (more re-identifications, but more false positives)

### Max Age
How long to keep tracks alive without detection:
- **15-20 frames**: Quick disappearance (~0.5-0.7 seconds)
- **20-30 frames**: Balanced (~0.7-1.0 seconds)
- **30-60 frames**: Long persistence (~1-2 seconds)

### Detection Skip
Run detection every N frames:
- **1**: Every frame (slowest, most accurate)
- **2-3**: Good balance (recommended)
- **4-5**: Faster but may miss fast motion

---

## 📊 Comparison

| Feature | DeepSORT Persistent | StrongSORT |
|---------|-------------------|------------|
| **Ease of Use** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| **Re-ID Accuracy** | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **Speed** | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| **Occlusion Handling** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| **Persistent Memory** | ✅ Disk-based | ✅ Disk-based |
| **Cross-session** | ✅ Yes | ✅ Yes |

---

## 🎯 Which One Should I Use?

### Use **Persistent DeepSORT** if:
- You want the simplest solution
- You're already familiar with DeepSORT
- You need both YOLO and SSD versions
- You want minimal code changes

### Use **StrongSORT** if:
- You need the best tracking performance
- You have fast-moving people
- You have frequent occlusions
- You want state-of-the-art results

---

## 💾 Gallery Files

Both solutions create gallery files:
- `reid_gallery.pkl` - DeepSORT Persistent
- `strongsort_gallery.pkl` - StrongSORT

**These files:**
- Store embeddings of all detected people
- Persist across sessions (survive restart)
- Automatically saved on exit (Ctrl+C or 'q')
- Can be deleted to reset all IDs

**To reset IDs:**
```bash
rm reid_gallery.pkl strongsort_gallery.pkl
```

---

## 🔍 How Re-ID Works

1. **Person enters frame**
   - Detector finds bounding box
   - OSNet extracts appearance features (512-dim vector)
   - Compare against gallery embeddings

2. **Match found** (cosine distance < threshold)
   - Restore previous ID
   - Update gallery with new embedding
   - Print: "✓ Recognized returning person: ID X"

3. **No match found**
   - Assign new ID
   - Add to gallery
   - Print: "✓ New person detected: ID X"

4. **Person leaves frame**
   - Track deleted after max_age frames
   - Embeddings saved to gallery
   - ID preserved for future re-entry

---

## 🛠️ Troubleshooting

### IDs keep changing
- **Decrease** `REID_THRESHOLD` (make matching stricter)
- **Increase** `nn_budget` (store more embeddings)
- **Increase** `max_age` (keep tracks alive longer)

### Same person gets multiple IDs
- **Increase** `REID_THRESHOLD` (make matching more lenient)
- Improve lighting conditions
- Ensure person is fully visible (not occluded)

### Boxes don't disappear
- **Decrease** `max_age` parameter
- Current setting: 20 frames (~0.67 seconds at 30fps)

### Slow performance
- **Increase** `DETECTION_SKIP` (detect less frequently)
- Use smaller YOLO model (`yolov8n` instead of `yolov8s`)
- Reduce detection resolution

---

## 📈 Performance Tips

1. **Good lighting** - Helps OSNet extract better features
2. **Full body visible** - More reliable embeddings
3. **Stable camera** - Reduces motion blur
4. **Clear background** - Easier detection
5. **Consistent angle** - Better Re-ID across entries

---

## 🎓 Technical Details

### OSNet Models Available
- `osnet_x0_25` - Fastest, smallest (25% width)
- `osnet_x0_5` - Balanced (50% width) ⭐ **Recommended**
- `osnet_x0_75` - Larger (75% width)
- `osnet_x1_0` - Full size, most accurate

### Embedding Comparison
Uses **cosine distance**:
```
distance = 1 - (A · B) / (||A|| × ||B||)
```
- 0.0 = identical
- 1.0 = completely different
- Threshold 0.25 = 75% similarity required

---

## 📝 Example Output

```
Setting up device...
Using device: mps
Loading YOLOv8 detector (yolov8n.pt)...
✓ YOLO model loaded on mps
Loading OSNet model for Re-ID...
✓ Loaded 3 people from gallery
Opening webcam (ID: 1)...
✓ Webcam opened successfully

--- Starting Real-Time Tracker with Persistent Re-ID ---
Tracking all detected people with YOLOv8. Press 'q' to quit.
Gallery will be saved to: reid_gallery.pkl

✓ New person detected: ID 1
✓ New person detected: ID 2
✓ Recognized returning person: ID 1
✓ New person detected: ID 3

Saving gallery...
Tracking finished.
Gallery saved with 3 people
```

---

## 🚀 Next Steps

1. **Test the persistent trackers** - See if IDs are maintained
2. **Adjust thresholds** - Fine-tune for your environment
3. **Compare performance** - Try both DeepSORT and StrongSORT
4. **Check gallery files** - Verify embeddings are being saved

**Questions?** Check the code comments for detailed explanations!
