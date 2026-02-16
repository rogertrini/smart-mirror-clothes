# gestures_webcam.py
# Live webcam gesture recognition + hand bounding boxes with MediaPipe Tasks.
# Deps: pip install mediapipe opencv-python numpy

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

# -------- Settings --------
MIRROR_VIEW = True
WINDOW_NAME = "MediaPipe Gesture Recognizer (webcam)"
PADDING_PX = 10  # padding added around the hand box

# Colors / text
MARGIN = 10
FONT_SIZE = 0.9
FONT_THICKNESS = 2
COLOR_LABEL = (88, 205, 54)      # handedness
COLOR_GESTURE = (255, 255, 255)  # gesture text
COLOR_BOX = (0, 255, 255)        # bounding box
COLOR_BG = (32, 32, 32)          # text outline/background

# -------- Model (auto-download once) --------
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
    "gesture_recognizer/float16/latest/gesture_recognizer.task"
)
MODEL_PATH = "gesture_recognizer.task"
if not os.path.exists(MODEL_PATH):
    print("Downloading MediaPipe Gesture Recognizer model…")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

# -------- Helpers --------
def open_camera(index=0):
    """Open a webcam; try DirectShow first on Windows."""
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    return cap

def draw_text_with_bg(img_bgr, text, org, fg):
    """Readable text with a dark outline."""
    cv2.putText(img_bgr, text, org, cv2.FONT_HERSHEY_DUPLEX,
                FONT_SIZE, COLOR_BG, FONT_THICKNESS + 2, cv2.LINE_AA)
    cv2.putText(img_bgr, text, org, cv2.FONT_HERSHEY_DUPLEX,
                FONT_SIZE, fg, FONT_THICKNESS, cv2.LINE_AA)

def draw_hand_landmarks(img_rgb, hand_landmarks):
    """Draw landmarks + connections on an RGB image (numpy array)."""
    hand_proto = landmark_pb2.NormalizedLandmarkList()
    hand_proto.landmark.extend(
        [landmark_pb2.NormalizedLandmark(x=l.x, y=l.y, z=l.z) for l in hand_landmarks]
    )
    solutions.drawing_utils.draw_landmarks(
        img_rgb,
        hand_proto,
        solutions.hands.HAND_CONNECTIONS,
        solutions.drawing_styles.get_default_hand_landmarks_style(),
        solutions.drawing_styles.get_default_hand_connections_style(),
    )

# -------- Build recognizer (VIDEO mode) --------
base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.GestureRecognizerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=4,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

# -------- Webcam loop --------
cap = open_camera(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)   # try 640/1280/1920 etc.
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    raise RuntimeError("Cannot open webcam. Try index 1/2 or close apps using the camera.")

with vision.GestureRecognizer.create_from_options(options) as recognizer:
    print("Press ESC or W to quit.")
    t0 = time.perf_counter()

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break

        if MIRROR_VIEW:
            frame_bgr = cv2.flip(frame_bgr, 1)

        # Convert for MediaPipe
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        ts_ms = int((time.perf_counter() - t0) * 1000)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        # Run recognition
        result = recognizer.recognize_for_video(mp_image, ts_ms)

        # Start with RGB copy to draw landmarks there (as in MP examples)
        annotated_rgb = np.copy(frame_rgb)

        hand_lms_list = result.hand_landmarks or []
        handed_list = result.handedness or []   # list of [Category...] per hand
        gestures_list = result.gestures or []   # list of [Category...] per hand

        # Collect boxes + labels while drawing landmarks
        boxes = []  # list of (x1, y1, x2, y2, side, gesture_text)
        h, w, _ = annotated_rgb.shape

        for idx, hand_lms in enumerate(hand_lms_list):
            # Draw landmarks on RGB
            draw_hand_landmarks(annotated_rgb, hand_lms)

            # Bounding box from normalized landmarks
            xs = [lm.x for lm in hand_lms]
            ys = [lm.y for lm in hand_lms]
            x1 = int(min(xs) * w) - PADDING_PX
            y1 = int(min(ys) * h) - PADDING_PX
            x2 = int(max(xs) * w) + PADDING_PX
            y2 = int(max(ys) * h) + PADDING_PX
            x1 = max(0, x1); y1 = max(0, y1)
            x2 = min(w - 1, x2); y2 = min(h - 1, y2)

            # Handedness label
            side = "Hand"
            if idx < len(handed_list) and handed_list[idx]:
                side = handed_list[idx][0].category_name
            if MIRROR_VIEW:
                side = {"Left": "Right", "Right": "Left"}.get(side, side)

            # Gesture label
            if idx < len(gestures_list) and gestures_list[idx]:
                g = gestures_list[idx][0]
                gesture_text = f"{g.category_name} ({g.score:.2f})"
            else:
                gesture_text = "—"

            boxes.append((x1, y1, x2, y2, side, gesture_text))

        # Convert back to BGR for display and draw boxes/labels
        display_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)

        for (x1, y1, x2, y2, side, gesture_text) in boxes:
            # Rectangle
            cv2.rectangle(display_bgr, (x1, y1), (x2, y2), COLOR_BOX, 2)

            # Labels (stacked above box if possible)
            y_label = max(20, y1 - MARGIN)
            draw_text_with_bg(display_bgr, side, (x1, y_label), COLOR_LABEL)
            draw_text_with_bg(display_bgr, gesture_text, (x1, y_label + 24), COLOR_GESTURE)

        cv2.imshow(WINDOW_NAME, display_bgr)
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord('w'):
            break

cap.release()
cv2.destroyAllWindows()
