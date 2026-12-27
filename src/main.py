import cv2
from datetime import datetime

from src.filters import FILTERS

WINDOW_NAME = "Manipulated Webcam"


def save_snapshot(image):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"snapshot_{timestamp}.png"
    if cv2.imwrite(filename, image):
        print(f"Saved {filename}")
    else:
        print(f"Failed to save {filename}")


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Webcam not accessible")

    mode = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        output = FILTERS[mode](frame)
        cv2.imshow(WINDOW_NAME, output)

        key = cv2.waitKey(1) & 0xFF
        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            break

        if key == ord("n"):
            mode = (mode + 1) % len(FILTERS)
        elif key == ord("s"):
            save_snapshot(output)
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()