import cv2
import pyautogui
import time
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)
screen_w, screen_h = pyautogui.size()
last_click_time = 0
drag_mode = False

while True:
    ret, frame = cap.read()
    if not ret:
        break
    start_time = time.time()
    results = model(frame)
    annotated = results[0].plot()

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

            if (x2 - x1) * (y2 - y1) < 20000:  
                if time.time() - last_click_time > 1:  # delay klik
                    pyautogui.click()
                    last_click_time = time.time()
                    cv2.putText(annotated, "CLICK!", (cx, cy - 20),
             cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            elif (x2 - x1) * (y2 - y1) > 50000 and not drag_mode:
                pyautogui.mouseDown()
                drag_mode = True
                cv2.putText(annotated, "DRAG START", (cx, cy - 20),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

            elif drag_mode and (x2 - x1) * (y2 - y1) < 40000:
                pyautogui.mouseUp()
                drag_mode = False
                cv2.putText(annotated, "DRAG END", (cx, cy - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    fps = 1 / (time.time() - start_time)
    cv2.putText(annotated, f"FPS: {int(fps)}", (20, 40),
    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
    cv2.imshow("Advanced Hand Cursor Control", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
