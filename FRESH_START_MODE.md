# Fresh Start Mode - Gallery Auto-Delete

## What Changed

Modified `track_ssd_webcam_persistent.py` to automatically delete the gallery file on startup.

## Why This Change?

### Problems It Solves:
1. ✅ **Fixes "Ran out of input" error** - Corrupted pickle files no longer cause issues
2. ✅ **Fresh start every run** - No old data carrying over between sessions
3. ✅ **Easier testing** - Don't need to manually delete `reid_gallery.pkl`
4. ✅ **No confusion** - Each run starts with Person ID 1

### The Issue Before:
When the script crashed or was interrupted, the gallery pickle file could become corrupted, causing:
```
Warning: Could not load gallery: Ran out of input
```

## How It Works Now

### On Startup:
1. Check if `reid_gallery.pkl` exists
2. If yes → Delete it
3. Print: `✓ Deleted old gallery file: reid_gallery.pkl`
4. Create fresh gallery
5. Print: `✓ Starting with fresh gallery`

### During Run:
- Detects people normally
- Assigns IDs starting from 1
- Stores embeddings in memory

### On Exit:
- Saves gallery to disk (for debugging if needed)
- But it will be deleted on next run anyway

## Expected Console Output

```bash
$ python track_ssd_webcam_persistent.py

Setting up device...
Using device: mps
Loading SSD MobileNet V2 detector...
✓ SSD model loaded successfully
Loading OSNet model for Re-ID...
✓ Deleted old gallery file: reid_gallery.pkl  # ← NEW!
✓ Starting with fresh gallery                  # ← NEW!
Opening webcam (ID: 1)...
✓ Webcam opened successfully: 1920x1080

--- Starting Real-Time Tracker with Persistent Re-ID ---
✓ [21:27:35] New person detected: ID 1
✓ [21:27:40] New person detected: ID 2
...
```

## Trade-offs

### ✅ Benefits:
- No more corrupted pickle errors
- Predictable behavior every run
- Easier debugging
- Clean slate for testing

### ⚠️ Trade-offs:
- No persistence across sessions (but that's what you wanted!)
- Can't recognize people from previous runs
- Gallery file is essentially temporary now

## If You Want Persistence Back

To restore cross-session Re-ID, simply remove these lines (357-363):

```python
# Delete old gallery file to start fresh each time
if os.path.exists(GALLERY_PATH):
    try:
        os.remove(GALLERY_PATH)
        print(f"✓ Deleted old gallery file: {GALLERY_PATH}")
    except Exception as e:
        print(f"Warning: Could not delete old gallery: {e}")
```

## Alternative: Optional Fresh Start

If you want to make it optional, change the code to:

```python
# Configuration
FRESH_START = True  # Set to False to keep gallery between runs

# Later, before creating gallery:
if FRESH_START and os.path.exists(GALLERY_PATH):
    os.remove(GALLERY_PATH)
    print("✓ Starting fresh - deleted old gallery")
```

Then you can toggle it easily!

## Files Modified

- ✅ `track_ssd_webcam_persistent.py` - Lines 357-366
  - Added gallery deletion before initialization
  - Updated console messages

## Status

✅ **READY TO USE** - The script will now:
1. Delete old gallery on startup
2. Start fresh every time
3. Never have pickle corruption issues
4. Always begin with Person ID 1
