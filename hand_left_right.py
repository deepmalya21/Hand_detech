import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=2)

cap = cv2.VideoCapture(0)

while True:
    success, img = cap.read()
    if not success:
        break

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:

        for handLms, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):

            h, w, c = img.shape

            # Get wrist position (landmark 0)
            wrist = handLms.landmark[0]
            cx, cy = int(wrist.x * w), int(wrist.y * h)

            label = handedness.classification[0].label

            # Draw landmarks
            mp_draw.draw_landmarks(img, handLms, mp_hands.HAND_CONNECTIONS)

            # Put label near the hand
            cv2.putText(img, label, (cx-50, cy-20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.5, (0,255,0), 3)

    cv2.imshow("Left Right Hand Detection", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()