import cv2
import time
import numpy as np
import mediapipe as mp

# ---------------------------
# MODEL PATHS  (make sure all 3 files are in the folder)
# ---------------------------
OBJ_MODEL = "efficientdet_lite0.tflite"
GESTURE_MODEL = "gesture_recognizer.task"
FACE_MODEL = "face_landmarker.task"

# ---------------------------
# IMPORTS FOR TASKS
# ---------------------------
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.framework.formats import landmark_pb2
from mediapipe import solutions

# GLOBAL SETTINGS
MIRROR = True
WINDOW = "AI Vision Modes (1=Object, 2=Gesture, 3=Face)"

# ---------------------------
# INITIALIZE OBJECT DETECTOR
# ---------------------------
base_obj = mp_python.BaseOptions(model_asset_path=OBJ_MODEL)
obj_options = vision.ObjectDetectorOptions(
    base_options=base_obj,
    score_threshold=0.4,
    max_results=7
)
object_detector = vision.ObjectDetector.create_from_options(obj_options)

# ---------------------------
# INITIALIZE GESTURE RECOGNIZER
# ---------------------------
gesture_base = mp_python.BaseOptions(model_asset_path=GESTURE_MODEL)
gesture_options = vision.GestureRecognizerOptions(
    base_options=gesture_base,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)
gesture_recognizer = vision.GestureRecognizer.create_from_options(gesture_options)

# ---------------------------
# INITIALIZE FACE LANDMARKER
# ---------------------------
face_base = mp_python.BaseOptions(model_asset_path=FACE_MODEL)
face_options = vision.FaceLandmarkerOptions(
    base_options=face_base,
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False
)
face_landmarker = vision.FaceLandmarker.create_from_options(face_options)


# ===========================
# DRAW FUNCTIONS
# ===========================

def draw_object_detections(frame, detections):
    if not detections: return frame
    for det in detections:
        bbox = det.bounding_box
        x1, y1 = int(bbox.origin_x), int(bbox.origin_y)
        x2 = int(bbox.origin_x + bbox.width)
        y2 = int(bbox.origin_y + bbox.height)
        label = det.categories[0].category_name
        score = det.categories[0].score

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(frame, f"{label} {score:.2f}",
                    (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255,255,255), 2)
    return frame


def draw_gesture_result(frame, result):
    if not result.hand_landmarks: return frame
    h, w, _ = frame.shape

    for i, lm_set in enumerate(result.hand_landmarks):
        # bounding box
        xs = [lm.x for lm in lm_set]
        ys = [lm.y for lm in lm_set]
        x1, y1 = int(min(xs) * w), int(min(ys) * h)
        x2, y2 = int(max(xs) * w), int(max(ys) * h)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,255), 2)

        # gesture label
        gesture = "—"
        if result.gestures and len(result.gestures[i]) > 0:
            g = result.gestures[i][0]
            gesture = f"{g.category_name} ({g.score:.2f})"

        cv2.putText(frame, gesture, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)
    return frame

def draw_hand_landmarks(frame, hand_landmarks_list):
    """Draws landmarks and connections for each detected hand."""
    mp_drawing = solutions.drawing_utils
    mp_styles = solutions.drawing_styles
    mp_hands = solutions.hands

    h, w, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    annotated = frame_rgb.copy()

    for lms in hand_landmarks_list:
        # Convert to NormalizedLandmarkList proto
        proto = landmark_pb2.NormalizedLandmarkList()
        proto.landmark.extend([
            landmark_pb2.NormalizedLandmark(x=lm.x, y=lm.y, z=lm.z)
            for lm in lms
        ])

        # Draw landmarks + connections
        mp_drawing.draw_landmarks(
            image=annotated,
            landmark_list=proto,
            connections=mp_hands.HAND_CONNECTIONS,
            landmark_drawing_spec=mp_styles.get_default_hand_landmarks_style(),
            connection_drawing_spec=mp_styles.get_default_hand_connections_style()
        )

    return cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)

def draw_face_landmarks(frame, landmarks_list):
    if not landmarks_list:
        return frame

    mp_drawing = solutions.drawing_utils
    mp_styles = solutions.drawing_styles
    mp_mesh = solutions.face_mesh

    # Convert to RGB (required by drawing utils)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    annotated = frame_rgb.copy()

    # Custom Colors for Regions
    COLOR_EYE = (0, 255, 255)        # Yellow
    COLOR_EYEBROW = (255, 0, 255)    # Purple
    COLOR_LIPS = (0, 128, 255)       # Orange
    COLOR_FACE_CONTOUR = (0, 255, 0) # Green
    COLOR_TESSELATION = (100, 100, 255) # Light pink/blue

    for lms in landmarks_list:
        # Convert list → MP proto
        proto = landmark_pb2.NormalizedLandmarkList()
        proto.landmark.extend([
            landmark_pb2.NormalizedLandmark(x=lm.x, y=lm.y, z=lm.z)
            for lm in lms
        ])

        # -------- TESSELATION (full mesh) ----------
        mp_drawing.draw_landmarks(
            image=annotated,
            landmark_list=proto,
            connections=mp_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_drawing.DrawingSpec(
                color=COLOR_TESSELATION, thickness=1, circle_radius=0
            ),
        )

        # -------- EYES ----------
        mp_drawing.draw_landmarks(
            annotated, proto,
            mp_mesh.FACEMESH_LEFT_EYE,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_drawing.DrawingSpec(
                color=COLOR_EYE, thickness=2, circle_radius=1
            ),
        )
        mp_drawing.draw_landmarks(
            annotated, proto,
            mp_mesh.FACEMESH_RIGHT_EYE,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_drawing.DrawingSpec(
                color=COLOR_EYE, thickness=2, circle_radius=1
            ),
        )

        # -------- EYEBROWS ----------
        mp_drawing.draw_landmarks(
            annotated, proto,
            mp_mesh.FACEMESH_LEFT_EYEBROW,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_drawing.DrawingSpec(
                color=COLOR_EYEBROW, thickness=2, circle_radius=1
            ),
        )
        mp_drawing.draw_landmarks(
            annotated, proto,
            mp_mesh.FACEMESH_RIGHT_EYEBROW,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_drawing.DrawingSpec(
                color=COLOR_EYEBROW, thickness=2, circle_radius=1
            ),
        )

        # -------- LIPS ----------
        mp_drawing.draw_landmarks(
            annotated, proto,
            mp_mesh.FACEMESH_LIPS,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_drawing.DrawingSpec(
                color=COLOR_LIPS, thickness=2, circle_radius=1
            ),
        )

        # -------- FACE OUTER CONTOUR ----------
        mp_drawing.draw_landmarks(
            annotated, proto,
            mp_mesh.FACEMESH_FACE_OVAL,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_drawing.DrawingSpec(
                color=COLOR_FACE_CONTOUR, thickness=2, circle_radius=1
            ),
        )

    return cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)



# ===========================
# MAIN LOOP
# ===========================

def run():
    mode = 1  # start in object detection
    print("\nAI Vision System")
    print("1 = Object Detection")
    print("2 = Hand Gestures")
    print("3 = Face Landmarker")
    print("Q = Quit\n")

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1280, 720)

    t0 = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret: break
        if MIRROR: frame = cv2.flip(frame, 1)

        timestamp = int((time.perf_counter() - t0) * 1000)

        if mode == 1:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = object_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            frame = draw_object_detections(frame, res.detections)

        elif mode == 2:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = gesture_recognizer.recognize_for_video(img, timestamp)
            # Draw landmarks first
            frame = draw_hand_landmarks(frame, res.hand_landmarks or [])

            # Then draw bounding boxes + gesture labels
            frame = draw_gesture_result(frame, res)


        elif mode == 3:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = face_landmarker.detect_for_video(img, timestamp)
            frame = draw_face_landmarks(frame, res.face_landmarks)

        # MODE LABEL
        cv2.putText(frame, f"MODE: {mode}", (20, 40),
                    cv2.FONT_HERSHEY_DUPLEX, 1.0, (255,255,255), 2)

        cv2.imshow(WINDOW, frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('1'): mode = 1
        if key == ord('2'): mode = 2
        if key == ord('3'): mode = 3
        if key in [ord('q'), ord('Q')]:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()




