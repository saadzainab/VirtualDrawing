import cv2
import numpy as np
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
 
 
# -------------------------
# Load MediaPipe model
# -------------------------
model_path = "hand_landmarker.task"
 
base_options = python.BaseOptions(model_asset_path=model_path)
 
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)
 
hand_landmarker = vision.HandLandmarker.create_from_options(options)
 
 
# -------------------------
# Drawing settings
# -------------------------
colors = {
    "r": (0, 0, 255),   # Red
    "g": (0, 255, 0),   # Green
    "b": (255, 0, 0),   # Blue
}
 
current_color = colors["g"]
eraser = False
 
DRAW_THICKNESS = 5
ERASER_THICKNESS = 40
 
# How many consecutive "bad" frames (gesture lost / hand not found) we
# tolerate before actually breaking the stroke. 
MISS_TOLERANCE = 4
 
# Smoothing factor for the fingertip position (0 = no smoothing, closer to
# 1 = heavier smoothing / more lag). This removes small jitter that makes
# lines look jagged, without meaningfully affecting responsiveness.
SMOOTHING = 0.5
 
 
# -------------------------
# Gesture detection (orientation-independent)
# -------------------------
def landmark_dist(a, b):
    """Euclidean distance between two normalized landmarks (x,y only)."""
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5
 
 
def finger_extended(hand, tip_idx, pip_idx, wrist_idx=0, margin=1.1):

    wrist = hand[wrist_idx]
    d_tip = landmark_dist(hand[tip_idx], wrist)
    d_pip = landmark_dist(hand[pip_idx], wrist)
    return d_tip > d_pip * margin
 
 
def get_finger_states(hand):
    return {
        "index":  finger_extended(hand, 8, 6),
        "middle": finger_extended(hand, 12, 10),
        "ring":   finger_extended(hand, 16, 14),
        "pinky":  finger_extended(hand, 20, 18),
    }
 
 
def index_only_up(states):
    return (
        states["index"]
        and not states["middle"]
        and not states["ring"]
        and not states["pinky"]
    )
 
 
# -------------------------
# Webcam
# -------------------------
cap = cv2.VideoCapture(0)
 
canvas = None
 
# Last CONFIRMED drawing point (used to draw the line segment each frame)
prev_x, prev_y = 0, 0
 
# Smoothed fingertip position (raw detections are jittery frame to frame)
smooth_x, smooth_y = None, None
 
# Counts consecutive frames where we did NOT get a valid drawing gesture.
# The stroke only actually breaks once this exceeds MISS_TOLERANCE.
miss_count = 0
 
while True:
    ret, frame = cap.read()
    if not ret:
        break
 
    frame = cv2.flip(frame, 1)
 
    if canvas is None:
        canvas = np.zeros_like(frame)
 
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = hand_landmarker.detect(mp_image)
 
    drawing = False
    frame_had_gesture = False
 
    if result.hand_landmarks:
        height, width, _ = frame.shape
        hand = result.hand_landmarks[0]
 
        states = get_finger_states(hand)
        frame_had_gesture = index_only_up(states)
 
        # Raw fingertip position in pixels
        tip = hand[8]
        raw_x = int(tip.x * width)
        raw_y = int(tip.y * height)
 
        # Exponential smoothing to reduce jitter/zigzag in the line
        if smooth_x is None:
            smooth_x, smooth_y = raw_x, raw_y
        else:
            smooth_x = int(SMOOTHING * smooth_x + (1 - SMOOTHING) * raw_x)
            smooth_y = int(SMOOTHING * smooth_y + (1 - SMOOTHING) * raw_y)
 
        x, y = smooth_x, smooth_y
 
        cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)
 
        debug_text = "Idx:{} Mid:{} Ring:{} Pinky:{}".format(
            int(states["index"]), int(states["middle"]),
            int(states["ring"]), int(states["pinky"])
        )
        cv2.putText(frame, debug_text, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
 
        if frame_had_gesture:
            # Valid gesture this frame - reset the miss counter and draw.
            miss_count = 0
            drawing = True
 
            if prev_x != 0 and prev_y != 0:
                thickness = ERASER_THICKNESS if eraser else DRAW_THICKNESS
                color = (0, 0, 0) if eraser else current_color
                cv2.line(canvas, (prev_x, prev_y), (x, y), color, thickness)
 
            prev_x, prev_y = x, y
 
        else:
            # Gesture not detected this frame - don't immediately break the
            # stroke. Only reset prev point once we've missed too many
            # frames in a row (real intentional stop, not just noise).
            miss_count += 1
            if miss_count > MISS_TOLERANCE:
                prev_x, prev_y = 0, 0
            else:
                # Still within tolerance - keep "drawing" so the on-screen
                # status doesn't flicker, and keep prev point alive so the
                # next good frame reconnects the line smoothly.
                drawing = True
 
    else:
        # No hand at all this frame - same grace-period logic applies.
        miss_count += 1
        if miss_count > MISS_TOLERANCE:
            prev_x, prev_y = 0, 0
            smooth_x, smooth_y = None, None
 
    output = cv2.add(frame, canvas)
 
    status = "DRAWING" if drawing else "idle"
    cv2.putText(output, "r:red g:green b:blue e:eraser c:clear  [{}]".format(status),
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
 
    cv2.imshow("Virtual Drawing", output)
 
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("r"):
        current_color = colors["r"]
        eraser = False
    elif key == ord("g"):
        current_color = colors["g"]
        eraser = False
    elif key == ord("b"):
        current_color = colors["b"]
        eraser = False
    elif key == ord("e"):
        eraser = True
    elif key == ord("c"):
        canvas = np.zeros_like(frame)
 
cap.release()
cv2.destroyAllWindows()