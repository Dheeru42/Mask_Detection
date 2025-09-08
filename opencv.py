import cv2
import numpy as np
import tensorflow
from tensorflow import keras
from keras.models import load_model
import os, warnings

# Hide TensorFlow logs
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# Hide protobuf warnings
warnings.filterwarnings("ignore", category=UserWarning, module="google.protobuf")

# Load the saved model
loaded_model = load_model("model001.h5",compile=False)

# Load OpenCV DNN face detector
modelFile = "res10_300x300_ssd_iter_140000.caffemodel"
configFile = "deploy.prototxt"
net = cv2.dnn.readNetFromCaffe(configFile, modelFile)

# Face detection function using DNN
def detect_faces(frame, conf_threshold=0.5):
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                                 (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()

    faces = []
    for i in range(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > conf_threshold:
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            # Ensure box is within frame
            startX, startY = max(0, startX), max(0, startY)
            endX, endY = min(w - 1, endX), min(h - 1, endY)

            faces.append((startX, startY, endX, endY))
    return faces

# Prediction function
def prediction(frame):
    results = []
    faces = detect_faces(frame)
    if faces:
        face = cv2.resize(frame, (224, 224))
        face = face.astype("float32") / 255.0
        face = np.expand_dims(face, axis=0)

        pred = loaded_model.predict(face, verbose=0)
        confidence = float(np.max(pred))
        class_idx = int(np.argmax(pred))
        label = "Masked" if class_idx == 1 else "Unmasked"

        results.append({"label": label, "confidence": confidence})
    return results
