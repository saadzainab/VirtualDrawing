import cv2
import mediapipe as mp

# MediaPipe Tasks imports
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# -----------------------------
# Load Hand Landmarker Model
# -----------------------------

model_path = "hand_landmarker.task"


base_options = python.BaseOptions(
    model_asset_path=model_path
)


options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1
)


hand_landmarker = vision.HandLandmarker.create_from_options(
    options
)


# -----------------------------
# Open Webcam
# -----------------------------

cap = cv2.VideoCapture(0)


while True:

    ret, frame = cap.read()

    if not ret:
        break


    # Mirror view
    frame = cv2.flip(frame, 1)


    # OpenCV uses BGR
    # MediaPipe expects RGB
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # Convert to MediaPipe Image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )


    # Detect hands
    result = hand_landmarker.detect(mp_image)


    # -----------------------------
    # Read Landmarks
    # -----------------------------

    if result.hand_landmarks:

        for hand_landmarks in result.hand_landmarks:

                    # Get frame size
            height, width, _ = frame.shape

            for index, landmark in enumerate(hand_landmarks):

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                # Draw landmark point
                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 255, 0),
                    -1
                )

    cv2.imshow(
        "Hand Detection",
        frame
    )


    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()