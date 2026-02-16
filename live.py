# hands_webcam.py
# Install deps first (inside your venv if you made one):
#   pip install mediapipe opencv-python numpy

import os
import time
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# ---------- Settings ----------
MIRROR_VIEW = True  # Keep selfie-style preview; we’ll swap Left/Right labels.

# Drawing tweaks
MARGIN = 10
FONT_SIZE = 1
FONT_THICKNESS = 1
HANDEDNESS_TEXT_COLOR = (88, 205, 54)  # vibrant green

# ---------- Helpers ----------
def draw_landmarks_on_image(rgb_image, detection_result, mirror_view=False):
    """
    Draws hand landmarks and a handedness label on an RGB image (numpy array).
    If mirror_view=True, swaps 'Left' <-> 'Right' to match real-world handedness.
    """
    annotated_image = np.copy(rgb_image)
    hand_landmarks_list = detection_result.hand_landmarks or []
    handedness_list = detection_result.handedness or []

    for idx, hand_landmarks in enumerate(hand_landmarks_list):
        handedness = handedness_list[idx] if idx < len(handedness_list) else []

        # Convert to a proto so we can use drawing_utils styles
        hand_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
        hand_landmarks_proto.landmark.extend([
            landmark_pb2.NormalizedLandmark(x=lmk.x, y=lmk.y, z=lmk.z)
            for lmk in hand_landmarks
        ])

        solutions.drawing_utils.draw_landmarks(
            annotated_image,
            hand_landmarks_proto,
            solutions.hands.HAND_CONNECTIONS,
            solutions.drawing_styles.get_default_hand_landmarks_style(),
            solutions.drawing_styles.get_default_hand_connections_style(),
        )

        # Label near top-left of the hand
        h, w, _ = annotated_image.shape
        xs = [lmk.x for lmk in hand_landmarks]
        ys = [lmk.y for lmk in hand_landmarks]
        text_x = int(min(xs) * w)
        text_y = max(0, int(min(ys) * h) - MARGIN)

        label = handedness[0].category_name if handedness else "Hand"
        if mirror_view:
            if label == "Left":
                label = "Right"
            elif label == "Right":
                label = "Left"

        cv2.putText(
            annotated_image,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_DUPLEX,
            FONT_SIZE,
            HANDEDNESS_TEXT_COLOR,
            FONT_THICKNESS,
            cv2.LINE_AA,
        )
    return annotated_image

def open_camera(index=0):
    """Open a webcam; try DirectShow first on Windows."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    return cap

# ---------- Model (auto-download if missing) ----------
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = "hand_landmarker.task"

if not os.path.exists(MODEL_PATH):
    print("Downloading MediaPipe Hand Landmarker model…")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

# ---------- Build detector (VIDEO mode) ----------
base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

# ---------- Webcam loop ----------
cap = open_camera(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam. Try index 1/2, or close other apps using the camera.")

with vision.HandLandmarker.create_from_options(options) as detector:
    print("Press ESC or Q to quit.")
    t0 = time.perf_counter()  # for monotonically increasing timestamps

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break

        if MIRROR_VIEW:
            frame_bgr = cv2.flip(frame_bgr, 1)  # selfie preview

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        ts_ms = int((time.perf_counter() - t0) * 1000)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = detector.detect_for_video(mp_image, ts_ms)

        annotated_rgb = draw_landmarks_on_image(frame_rgb, result, mirror_view=MIRROR_VIEW)
        annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)

        cv2.imshow("MediaPipe Hands (webcam)", annotated_bgr)
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
