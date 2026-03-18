import cv2
import mediapipe as mp
import pyautogui
import numpy as np

pyautogui.FAILSAFE = False

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

prev_y = 0

def fingers_up(lm_list):
    fingers = []

    # Thumb (optional ignore)
    fingers.append(1 if lm_list[4][0] < lm_list[3][0] else 0)

    # Other fingers
    tips = [8, 12, 16, 20]
    for tip in tips:
        fingers.append(1 if lm_list[tip][1] < lm_list[tip-2][1] else 0)

    return fingers

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            lm_list = []
            for id, lm in enumerate(hand_landmarks.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((cx, cy))

            fingers = fingers_up(lm_list)

            # ✌ Scroll Mode → Only Index + Middle finger up
            if fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 0 and fingers[4] == 0:

                current_y = lm_list[8][1]

                if prev_y != 0:
                    diff = prev_y - current_y

                    # Scroll sensitivity
                    if abs(diff) > 5:
                        pyautogui.scroll(int(diff * 3))

                prev_y = current_y

                cv2.putText(frame, "SCROLL MODE", (50, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)
            else:
                prev_y = 0

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Scroll Control", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()