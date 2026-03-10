import cv2
import mediapipe as mp
import pyautogui
import math

cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=2)

mp_draw = mp.solutions.drawing_utils

screen_w, screen_h = pyautogui.size()

prev_x, prev_y = 0, 0
smooth = 5

dragging = False

while True:

    success, img = cap.read()
    img = cv2.flip(img,1)

    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    if results.multi_hand_landmarks:

        for handLms, handType in zip(results.multi_hand_landmarks,
                                     results.multi_handedness):

            label = handType.classification[0].label

            h,w,c = img.shape

            index = handLms.landmark[8]
            thumb = handLms.landmark[4]
            middle = handLms.landmark[12]
            ring = handLms.landmark[16]

            x1,y1 = int(index.x*w), int(index.y*h)
            x2,y2 = int(thumb.x*w), int(thumb.y*h)
            x3,y3 = int(middle.x*w), int(middle.y*h)
            x4,y4 = int(ring.x*w), int(ring.y*h)

            mp_draw.draw_landmarks(img,handLms,
                                   mp_hands.HAND_CONNECTIONS)

            cv2.circle(img,(x1,y1),10,(0,255,0),-1)

            cv2.putText(img,label,(x1-30,y1-30),
                        cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,0),2)

            if label == "Right":

                # Cursor movement
                screen_x = screen_w * index.x
                screen_y = screen_h * index.y

                cur_x = prev_x + (screen_x - prev_x)/smooth
                cur_y = prev_y + (screen_y - prev_y)/smooth

                pyautogui.moveTo(cur_x,cur_y)

                prev_x, prev_y = cur_x, cur_y

                # Left Click (thumb + index)
                click_dist = math.hypot(x2-x1,y2-y1)

                if click_dist < 30:
                    pyautogui.click()

                # Right Click (index + middle)
                right_dist = math.hypot(x3-x1,y3-y1)

                if right_dist < 30:
                    pyautogui.rightClick()

                # Drag Gesture (index + ring)
                drag_dist = math.hypot(x4-x1,y4-y1)

                if drag_dist < 30 and not dragging:
                    pyautogui.mouseDown()
                    dragging = True

                if drag_dist > 40 and dragging:
                    pyautogui.mouseUp()
                    dragging = False

                # Scroll gesture (index + middle vertical)
                scroll_distance = abs(y1-y3)

                if scroll_distance < 40:

                    if y1 < h/2:
                        pyautogui.scroll(50)
                    else:
                        pyautogui.scroll(-50)

    cv2.imshow("AI Virtual Mouse",img)

    if cv2.waitKey(1)==27:
        break

cap.release()
cv2.destroyAllWindows()