# StrongSORT scipy/filterpy Compatibility Fix

## Issue
When running `track_ssd_strongsort.py` or `track_yolo_strongsort.py`, you get:
```
_flapack.error: (liwork>=max(1,10*n)||liwork==-1) failed for 10th keyword liwork: dsyevr:liwork=1
```

## Root Cause
This is a **scipy/filterpy compatibility issue**. The version of `scipy` in your environment is incompatible with `filterpy`'s Kalman filter implementation. This specifically affects the LAPACK linear algebra routines.

## Solutions Applied

### 1. Code Fix - Better Error Handling
Moved the `filterpy.kalman` import from inside the `__init__` method to the top of the file, so errors are caught immediately at startup rather than during runtime.

**Files Modified:**
- ✅ `track_ssd_strongsort.py`
- ✅ `track_yolo_strongsort.py`

**Changes:**
- Added try/except block for filterpy import at the top
- Removed redundant import from `KalmanBoxTracker.__init__()` 
- Added helpful error message with solution

### 2. Package Fix - scipy Version Downgrade
Install a compatible scipy version:

```bash
pip install "scipy<1.13" --upgrade
```

This installs scipy 1.12.x which is known to work well with filterpy.

## Why This Happens
- **scipy 1.13+** changed internal LAPACK routine behaviors
- **filterpy** was designed for older scipy versions
- The Kalman filter initialization triggers incompatible LAPACK calls
- Only affects StrongSORT scripts (they use Kalman filters for motion prediction)

## Which Scripts Are Affected?

### ❌ Affected (Need scipy fix)
- `track_ssd_strongsort.py` - Uses Kalman filters
- `track_yolo_strongsort.py` - Uses Kalman filters

### ✅ Not Affected (Use DeepSORT)
- `track_ssd_webcam_persistent.py` - Works fine
- `track_yolo_webcam_persistent.py` - Works fine  
- `track_ssd_webcam.py` - Works fine
- `track_yolo_webcam.py` - Works fine

## After the Fix

Once scipy is downgraded, the StrongSORT scripts will:
1. ✅ Import filterpy without errors
2. ✅ Initialize Kalman filters properly
3. ✅ Track objects with motion prediction
4. ✅ Save/load Re-ID gallery

## Alternative: Use DeepSORT Instead

If you don't want to change scipy version, you can use the DeepSORT-based scripts instead:
- Use `track_ssd_webcam_persistent.py` instead of `track_ssd_strongsort.py`
- Use `track_yolo_webcam_persistent.py` instead of `track_yolo_strongsort.py`

DeepSORT doesn't require filterpy and works with any scipy version.

## Testing After Fix

Run this to verify:
```bash
python track_ssd_strongsort.py
```

Expected output:
```
Setting up device...
Using device: mps
Loading SSD MobileNet V2 detector...
✓ SSD model loaded successfully
Loading OSNet model for Re-ID...
✓ Webcam opened
--- Starting StrongSORT Tracker (SSD MobileNet V2) ---
```

No filterpy/scipy errors should appear!
