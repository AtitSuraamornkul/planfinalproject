# CRITICAL FIXES TO APPLY

# 1. Fix detection scaling (Line ~281)
# BEFORE:
for det in detections:
    det[0][0] *= scale_x
    det[0][1] *= scale_y
    det[0][2] *= scale_x
    det[0][3] *= scale_y

# AFTER:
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




# 2. Fix display ID fallback (Line ~357)
# BEFORE:
if display_id is None:
    display_id = 0

# AFTER:
if display_id is None:
    display_id = f"T{track.track_id}"  # T for "Tentative"
    color = (128, 128, 128)  # Gray for unidentified


🎯 Key Changes Explained
1. Adaptive Spatial Constraints
python# Old behavior: Strict distance check
if spatial_dist > self.min_spatial_distance:
    continue  # Always rejected

# New behavior: Time-aware relaxation
if time_away > 10_seconds:
    ignore_spatial_constraint()  # Could be anywhere
elif time_away > 2_seconds:
    allow_3x_normal_distance()  # Moved around
else:
    strict_distance_check()  # Just left frame
2. Don't Delete Mappings Immediately
python# Old: Immediately forget the person
def remove_track(self, track_id):
    self.track_to_person.pop(track_id, None)  # ❌

# New: Keep mapping for re-identification
def remove_track(self, track_id):
    # Only remove position, keep mapping
    self.track_positions.pop(track_id, None)  # ✓
3. Always Try Re-Identification for New Tracks
python# Now when you return with a NEW track_id:
# 1. Check if already mapped → No
# 2. Try match_embedding() → YES! Finds your old person_id
# 3. Assign old person_id to new track_id
# 4. You get your original ID back! ✓
4. More Lenient Threshold for Re-entries
python# For NEW tracks (returning people):
threshold = self.reid_threshold * 1.3  # 30% more lenient

# This helps catch you even if lighting/angle changed slightly
```

## 🧪 Testing the Fix

After applying these changes, test it:

1. **Walk in frame** → Should get Person ID 1
2. **Walk out of frame for 3 seconds**
3. **Walk back in** → Should get Person ID 1 again (not 2!)
4. **Walk out for 15 seconds** → spatial constraint completely relaxed
5. **Walk back in** → Should STILL get Person ID 1

The console should show:
```
✓ NEW PERSON: Track 1 assigned Person 1
[you leave frame]
[you return]
✓ RE-IDENTIFIED: Track 2 matched to Person 1