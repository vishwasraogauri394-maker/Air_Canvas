import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

cap = cv2.VideoCapture(0)
canvas = None
prev_x, prev_y = None, None

colors = [
    (255, 0, 255),
    (255, 0, 0),
    (0, 255, 0),
    (0, 255, 255),
    (0, 165, 255),
    (255, 255, 255)
]
color_index = 0

while True:
    success, frame = cap.read()
    if not success:
        print("Camera not available")
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    if canvas is None:
        canvas = np.zeros_like(frame)

    # Square grid
    for x in range(0, w, 40):
        cv2.line(frame, (x, 0), (x, h), (60, 60, 60), 1)
    for y in range(0, h, 40):
        cv2.line(frame, (0, y), (w, y), (60, 60, 60), 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)
    print("Hand detected:", bool(result.multi_hand_landmarks))

    drawing = False
 

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:
            lm = hand.landmark

            # Index finger tip and joints
            ix, iy = int(lm[8].x * w), int(lm[8].y * h)

            index_up = lm[8].y < lm[6].y
            middle_down = lm[12].y > lm[10].y

            if index_up and middle_down:
                drawing = True
                cv2.circle(frame, (ix, iy), 8, colors[color_index], -1)

                if prev_x is not None:
                    cv2.line(
                        canvas,
                        (prev_x, prev_y),
                        (ix, iy),
                        colors[color_index],
                        5
                    )

                prev_x, prev_y = ix, iy
            else:
                prev_x, prev_y = None, None

    else:
        prev_x, prev_y = None, None

    # Display drawing over camera
    frame = cv2.add(frame, canvas)

    cv2.putText(
        frame,
        "INDEX UP + MIDDLE DOWN = DRAW",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2
    )
    cv2.putText(
        frame,
        "N: Change Color | C: Clear | Q: Quit",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2
    )

    cv2.imshow("Gauri Air Canvas", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break
    elif key == ord("c"):
        canvas[:] = 0
    elif key == ord("n"):
        color_index = (color_index + 1) % len(colors)

cap.release()
hands.close()
cv2.destroyAllWindows()