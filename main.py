import cv2
from ultralytics import YOLO
from flask import Flask
import threading

app = Flask(__name__)

vehicle_count_global = 0
signal_global = "Starting..."
ambulance_detected = False

# Load model
model = YOLO("yolov8n.pt")


def traffic_detection():
    global vehicle_count_global, signal_global, ambulance_detected

    cap = cv2.VideoCapture("traffic.mp4")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)

        vehicle_count = 0
        ambulance_detected = False

        for result in results:
            boxes = result.boxes
            names = model.names

            for box in boxes:
                cls = int(box.cls[0])
                label = names[cls]

                # Vehicle classes
                if cls in [2, 3, 5, 7]:
                    vehicle_count += 1

                # Ambulance detection (simple logic)
                if "ambulance" in label.lower():
                    ambulance_detected = True

            frame = result.plot()

        # 🚑 Ambulance Priority
        if ambulance_detected:
            signal = "🚑 GREEN - Ambulance Priority"
            color = (0, 255, 0)

        else:
            # Smart Traffic Logic
            if vehicle_count < 5:
                signal = "GREEN - Low Traffic"
                color = (0, 255, 0)

            elif vehicle_count < 15:
                signal = "YELLOW - Medium Traffic"
                color = (0, 255, 255)

            else:
                signal = "RED - Heavy Traffic"
                color = (0, 0, 255)

        vehicle_count_global = vehicle_count
        signal_global = signal

        cv2.putText(frame, f"Vehicles: {vehicle_count}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.putText(frame, signal, (20, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        cv2.imshow("AI Traffic System", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


@app.route('/')
def dashboard():
    return f"""
    <h1>🚦 AI Traffic Dashboard</h1>
    <h2>🚗 Vehicles: {vehicle_count_global}</h2>
    <h2>🚦 Signal: {signal_global}</h2>
    <meta http-equiv="refresh" content="2">
    """


if __name__ == "__main__":
    t1 = threading.Thread(target=traffic_detection)
    t1.start()

    app.run(debug=True)