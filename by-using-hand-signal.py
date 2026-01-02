import time
import cv2
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
HandLandmarkerResult = mp.tasks.vision.HandLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode

HAND_CONNECTIONS = [
    (0,1), (1,2), (2,3), (3,4),
    (0,5), (5,6), (6,7), (7,8),
    (0,9), (9,10), (10,11), (11,12),
    (0,13), (13,14), (14,15), (15,16),
    (0,17), (17,18), (18,19), (19,20)
]

latest_result = None

def result_callback(result: HandLandmarkerResult, output_image: mp. Image, timestamp_ms: int):
    """Store latest detection result for drawing in the main loop."""

    global latest_result
    latest_result = result

def draw_landmarks(frame_bgr, result: HandLandmarkerResult):
    """Draws landmarks, connections, and handedness on the given BGR frame."""
    if not result or not result.hand_landmarks:
        return frame_bgr
    h, w = frame_bgr.shape[:2]

    for i, landmarks in enumerate(result.hand_landmarks):
        for lm in landmarks:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame_bgr, (cx, cy), 4, (0,255,0), cv2.FILLED)

        for a,b in HAND_CONNECTIONS:
            ax, ay = int(landmarks[a].x * w), int(landmarks[a].y * h)
            bx, by = int(landmarks[b].x * w), int(landmarks[b].y * h)
            cv2.line(frame_bgr, (ax, ay), (bx, by), (255,0,0),2)

        if result.handedness and len(result.handedness) > i and len(result.handedness[i]) > 0:
            label = result.handedness[i][0].category_name
            score = result.handedness[i][0].score

            wx, wy = int(landmarks[0].x * w), int(landmarks[0].y * h)
            cv2.putText(frame_bgr, f"{label} ({score:.2f})", (wx + 10, wy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255),2)
    return frame_bgr

def main():
    # Configure hand landmarker
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
        running_mode=VisionRunningMode.LIVE_STREAM,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        result_callback=result_callback
    )

    # Initialize
    with HandLandmarker.create_from_options(options) as landmarker:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Error: Could not access the webcam.")
            return

        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            frame_bgr = cv2.flip(frame_bgr, 1)  # Mirror view
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

            # Convert to MediaPipe Image
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

            # Timestamp in ms (integer)
            ts_ms = int(time.time() * 1000)

            # Asynchronous detection
            landmarker.detect_async(mp_image, ts_ms)

            # Draw latest results (if any)
            annotated = frame_bgr.copy()
            annotated = draw_landmarks(annotated, latest_result)

            cv2.imshow("Hand Gesture Control", annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
