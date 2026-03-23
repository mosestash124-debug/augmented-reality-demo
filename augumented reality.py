import cv2
import numpy as np
import random

# --- Webcam setup ---pl
cap = cv2.VideoCapture(0)
cap.set(3, 640)  # width
cap.set(4, 480)  # height

# Load face cascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Hand trail history
hand_trails = []

# Function to detect hands using skin color (HSV)


def detect_hand(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_skin = np.array([0, 20, 70], dtype=np.uint8)
    upper_skin = np.array([20, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)
    contours, _ = cv2.findContours(
        mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    hands = []
    for cnt in contours:
        if cv2.contourArea(cnt) > 2000:
            x, y, w, h = cv2.boundingRect(cnt)
            hands.append((x, y, w, h))
    return hands


while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # mirror effect
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # --- Face AR ---
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    for (x, y, w, h) in faces:
        # Transparent glasses
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y + int(h/4)),
                      (x + w, y + int(h/2)), (0, 255, 0), -1)
        alpha = 0.4
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

        # Hat (triangle)
        pts = np.array([[x, y], [x + w//2, y - h//2], [x + w, y]], np.int32)
        cv2.polylines(frame, [pts], True, (0, 0, 255), 3)

    # --- Hand AR ---
    hands = detect_hand(frame)
    for (x, y, w, h) in hands:
        cx, cy = x + w//2, y + h//2
        color = (random.randint(0, 255), random.randint(
            0, 255), random.randint(0, 255))
        # Sphere on hand
        cv2.circle(frame, (cx, cy), w//2, color, -1)
        hand_trails.append((cx, cy, color))

        # Random bubbles/stars
        for _ in range(3):
            dx, dy = random.randint(-20, 20), random.randint(-20, 20)
            radius = random.randint(3, 6)
            cv2.circle(frame, (cx + dx, cy + dy), radius, color, -1)

    # --- Draw hand trails ---
    for i, (cx, cy, color) in enumerate(hand_trails):
        radius = max(1, 8 - i // 5)
        cv2.circle(frame, (cx, cy), radius, color, -1)
    hand_trails = hand_trails[-50:]  # keep last 50 positions

    # Show frame
    cv2.imshow("Creative AR Demo", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
