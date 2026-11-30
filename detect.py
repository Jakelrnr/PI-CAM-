
import sys
import time

import cv2
from ultralytics import YOLO


def main():
    args = sys.argv[1:]

    camera = int(args[0]) if len(args) > 0 else 0
    width = int(args[1]) if len(args) > 1 else 1280
    height = int(args[2]) if len(args) > 2 else 720
    confidence = float(args[3]) if len(args) > 3 else 0.35

    # Load YOLO model
    model = YOLO("yolo11n.pt")

    # Default OpenCV camera capture
    cap = cv2.VideoCapture(camera)

    if not cap.isOpened():
        print("Could not open camera.")
        return

    # Request resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Camera opened: {actual_width}x{actual_height}")
    print("Detection starting...")

    last_report = time.perf_counter()

    try:
        while True:
            # Standard frame grabbing
            ret, frame = cap.read()

            if not ret:
                print("Failed to grab frame.")
                break

            view = frame.copy()

            # YOLO detection
            results = model.predict(
                source=frame,
                imgsz=640,
                conf=confidence,
                verbose=False,
            )

            found = 0

            for result in results:
                if result.boxes is None:
                    continue

                for box in result.boxes:
                    x1, y1, x2, y2 = map(
                        int, box.xyxy[0].tolist()
                    )

                    class_id = int(box.cls[0])
                    score = float(box.conf[0])
                    name = model.names.get(class_id, str(class_id))

                    label = f"{name} {score:.0%}"

                    cv2.rectangle(
                        view,
                        (x1, y1),
                        (x2, y2),
                        (40, 220, 80),
                        2
                    )

                    (tw, th), baseline = cv2.getTextSize(
                        label,
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        2
                    )

                    top = max(0, y1 - th - baseline - 6)

                    cv2.rectangle(
                        view,
                        (x1, top),
                        (x1 + tw + 8, y1),
                        (40, 220, 80),
                        -1
                    )

                    cv2.putText(
                        view,
                        label,
                        (x1 + 4, y1 - baseline - 3),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 0, 0),
                        2,
                        cv2.LINE_AA
                    )

                    found += 1

            # Calculate detection FPS
            now = time.perf_counter()
            fps = 1.0 / max(now - last_report, 1e-6)
            last_report = now

            cv2.putText(
                view,
                f"Objects: {found} | Detection: {fps:.1f} FPS",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )

            cv2.imshow("PI-CAM Object Detection", view)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
