from ultralytics import YOLO
import cv2

# ✅ Load the YOLOv8 model (make sure yolov8n.pt exists in the folder)
model = YOLO("yolov8n.pt")

# ✅ Load video file
cap = cv2.VideoCapture("traffic.mp4")

# Initialize total vehicle counter
total_vehicles = 0

# Vehicle class IDs for COCO dataset: car(2), motorcycle(3), bus(5), truck(7)
vehicle_classes = [2, 3, 5, 7]

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Run detection
    results = model(frame, conf=0.3)  # confidence threshold (optional)

    # Count vehicles in current frame
    current_vehicles = 0
    for det in results[0].boxes:
        if int(det.cls) in vehicle_classes:
            current_vehicles += 1
            
    total_vehicles += current_vehicles

    # Print count for current frame
    print(f"Current frame vehicles: {current_vehicles}")

    # Annotate frame with results
    annotated = results[0].plot()

    # Display vehicle counts on frame
    cv2.putText(annotated, f"Vehicles: {current_vehicles}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(annotated, f"Total: {total_vehicles}", (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

    # Show the annotated frame
    cv2.imshow("Vehicle Detection", annotated)

    # Exit on pressing 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()

# Final output
print(f"\nTotal vehicles detected: {total_vehicles}")
