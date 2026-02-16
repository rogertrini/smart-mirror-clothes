import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "efficientdet_lite0.tflite"   # Make sure model is in same folder

# Drawing parameters
BOX_COLOR = (0, 255, 0)
TEXT_COLOR = (255, 255, 255)

def draw_detections(frame, detections):
    h, w, _ = frame.shape

    if not detections:
        return frame

    for det in detections:
        bbox = det.bounding_box

        x1 = int(bbox.origin_x)
        y1 = int(bbox.origin_y)
        x2 = int(bbox.origin_x + bbox.width)
        y2 = int(bbox.origin_y + bbox.height)

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)

        # Get label & score
        category = det.categories[0]
        label = category.category_name
        score = category.score

        text = f"{label} {score:.2f}"

        cv2.putText(frame, text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, TEXT_COLOR, 2)

    return frame


def main():
    # load model
    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.ObjectDetectorOptions(
        base_options=base_options,
        score_threshold=0.4,
        max_results=7
    )
    detector = vision.ObjectDetector.create_from_options(options)

    # webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Cannot open webcam.")
        return

    print("Success! Object detection running. Press 'q' to exit.")

    # resizing window
    cv2.namedWindow("MediaPipe Object Detection", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("MediaPipe Object Detection", 1280, 720)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert frame → RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Run detection
        result = detector.detect(mp_image)

        # Draw on frame
        annotated = draw_detections(frame.copy(), result.detections)

        cv2.imshow("MediaPipe Object Detection", annotated)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
