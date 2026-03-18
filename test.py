import cv2
import mediapipe as mp
import pyautogui
import numpy as np

# Screen size
screen_width, screen_height = pyautogui.size()

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# Smooth movement variables
prev_x, prev_y = 0, 0
smoothening = 7

def get_distance(p1, p2):
    return np.hypot(p2[0] - p1[0], p2[1] - p1[1])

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

            if lm_list:
                index_finger = lm_list[8]
                middle_finger = lm_list[12]

                # Draw circles
                cv2.circle(frame, index_finger, 10, (0,255,0), -1)
                cv2.circle(frame, middle_finger, 10, (0,255,0), -1)

                # Convert coordinates
                screen_x = np.interp(index_finger[0], (0, w), (0, screen_width))
                screen_y = np.interp(index_finger[1], (0, h), (0, screen_height))

                # Smooth movement
                curr_x = prev_x + (screen_x - prev_x) / smoothening
                curr_y = prev_y + (screen_y - prev_y) / smoothening

                pyautogui.moveTo(curr_x, curr_y)
                prev_x, prev_y = curr_x, curr_y

                # Click detection (pinch)
                distance = get_distance(index_finger, middle_finger)

                if distance < 40:
                    cv2.putText(frame, "CLICK", (50, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 2, (0,0,255), 3)
                    pyautogui.click()
                    pyautogui.sleep(0.2)

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.imshow("Virtual Mouse", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()