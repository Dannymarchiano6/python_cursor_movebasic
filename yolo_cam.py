import cv2
import pyautogui
from ultralytics import YOLO


model = YOLO("yolov8n.pt")  

# Buka kamera
cap = cv2.VideoCapture(0)

screen_w, screen_h = pyautogui.size()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    annotated = results[0].plot()

    # Ambil semua deteksi
    for box in results[0].boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0]

        
        if cls == 0: 
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            
            screen_x = int(screen_w * (cx / frame.shape[1]))
            screen_y = int(screen_h * (cy / frame.shape[0]))

            pyautogui.moveTo(screen_x, screen_y)

    cv2.imshow("Hand Cursor Control", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
