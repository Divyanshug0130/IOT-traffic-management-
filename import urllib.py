from ultralytics import YOLO
import cv2

# ✅ Load the YOLOv8 model
model = YOLO('yolov8n.pt')  # Use yolov8n.pt for better accuracy

# ✅ Load the video
cap = cv2.VideoCapture('traffic.mp4')

# ✅ Initialize vehicle counter
total_vehicles = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # ✅ Perform detection
    results = model(frame, conf=0.3)  # Set confidence threshold

    # ✅ Initialize current frame vehicle count
    current_vehicles = 0

    # ✅ Check for detections
    boxes = results[0].boxes
    if boxes is not None:
        class_ids = boxes.cls.cpu().numpy()

        for class_id in class_ids:
            if int(class_id) in [2, 3, 5, 7]:  # 2=car, 3=motorbike, 5=bus, 7=truck
                current_vehicles += 1

    total_vehicles += current_vehicles

    # ✅ Annotate the frame with bounding boxes
    annotated = results[0].plot()

    # ✅ Overlay vehicle count on the frame
    cv2.putText(annotated, f"Vehicles: {current_vehicles}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(annotated, f"Total: {total_vehicles}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # ✅ Display the annotated frame
    cv2.imshow("Vehicle Detection", annotated)

    # ✅ Break on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ✅ Release resources
cap.release()
cv2.destroyAllWindows()

# ✅ Print final total
print(f"\nTotal vehicles detected: {total_vehicles}")
