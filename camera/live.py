"""Webcam entry point for the 2020 project. Run with Python 3.11."""
from pathlib import Path
import sys

import cv2
import dlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load_model():
    import tensorflow as tf

    model = tf.keras.applications.VGG16(
        include_top=False, weights=None, input_shape=(224, 224, 3), pooling="avg"
    )
    weights = np.fromfile(ROOT / "camera/vgg16.bin", dtype="<f4")
    offset = 0
    for layer in model.layers:
        values = []
        for variable in layer.weights:
            size = int(np.prod(variable.shape))
            values.append(weights[offset:offset + size].reshape(variable.shape))
            offset += size
        if values:
            layer.set_weights(values)
    if offset != weights.size:
        raise ValueError("Unexpected model size")
    return model


def eye_ratio(eye):
    vertical = np.linalg.norm(eye[1] - eye[5]) + np.linalg.norm(eye[2] - eye[4])
    width = np.linalg.norm(eye[0] - eye[3])
    return vertical / (2 * width) if width else None


class BlinkGate:
    def __init__(self):
        self.closed = self.total = 0
        self.previous = None

    def observe(self, rect, ear):
        if self.previous is not None:
            overlap = self.previous.intersect(rect).area()
            if overlap < 0.4 * max(self.previous.area(), rect.area()):
                self.closed = self.total = 0
        self.previous = rect
        if ear < 0.3:
            self.closed += 1
        else:
            self.total += int(self.closed >= 3)
            self.closed = 0
        return self.total >= 3


class Detector:
    def __init__(self):
        self.detect = dlib.get_frontal_face_detector()
        self.landmarks = dlib.shape_predictor(str(ROOT / "shape_predictor_68_face_landmarks.dat"))
        self.vectors = np.load(ROOT / "my_array.npy")
        self.vectors /= np.linalg.norm(self.vectors, axis=1, keepdims=True)
        self.labels = np.load(ROOT / "my_labels.npy")
        self.gate = BlinkGate()
        self.model = load_model()

    def classify(self, crop):
        image = cv2.resize(crop, (224, 224)).astype(np.float32) / 255
        features = self.model(image[None], training=False).numpy()[0]
        similarities = self.vectors @ features / np.linalg.norm(features)
        nearest = similarities.argmax()
        return ("FAKE - MASK" if self.labels[nearest] else "REAL"), 1 - similarities[nearest]

    def process(self, frame):
        frame = cv2.resize(frame, (450, round(450 * frame.shape[0] / frame.shape[1])))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detect(gray, 0)
        if len(faces) != 1:
            self.gate = BlinkGate()
            return frame, "ONE FACE REQUIRED" if faces else "NO FACE"
        rect = faces[0]
        points = np.array([(p.x, p.y) for p in self.landmarks(gray, rect).parts()])
        left, right = eye_ratio(points[36:42]), eye_ratio(points[42:48])
        if left is None or right is None:
            self.gate = BlinkGate()
            return frame, "EYES NOT FOUND"
        ear = (left + right) / 2
        x, y = max(0, rect.left()), max(0, rect.top())
        end_x, end_y = min(frame.shape[1], rect.right()), min(frame.shape[0], rect.bottom())
        status = "PHOTO ATTACK"
        if self.gate.observe(rect, ear):
            status, distance = self.classify(frame[y:end_y, x:end_x])
            status += f"  d={distance:.3f}"
        cv2.rectangle(frame, (x, y), (end_x, end_y), (255, 180, 0), 2)
        for point in points[36:48]:
            cv2.circle(frame, tuple(point), 2, (0, 255, 255), -1)
        return frame, f"{status} | EAR {ear:.2f} | {self.gate.total}/3"


def main():
    print("Loading VGGFace and dlib...")
    detector = Detector()
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    try:
        if not camera.isOpened():
            raise RuntimeError("Camera unavailable. Check permissions and close other camera apps.")
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Camera frame unavailable")
            view, status = detector.process(frame)
            cv2.putText(view, status, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            cv2.imshow("Anti-spoofing | Q to quit | R to reset", view)
            key = cv2.waitKey(1) & 255
            if key in (27, ord("q")):
                break
            if key == ord("r"):
                detector.gate = BlinkGate()
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
