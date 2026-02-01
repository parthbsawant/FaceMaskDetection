# detect_mask.py — Rectified and optimized version
import cv2
import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.models import load_model

# Suppress TensorFlow logs for cleaner output
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# --- Configuration ---
CONFIDENCE_THRESHOLD = 0.8  # Higher threshold for better accuracy, adjust 0.7-0.9
MODEL_PATH = "model/mask_detector_model.h5"
# Must match the input size used in train_model.py
MODEL_INPUT_SIZE = (100, 100) 

print("🔧 Loading mask detection model...")
try:
    model = load_model(MODEL_PATH)
    print("✅ Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("Please ensure you have run 'train_model.py' successfully.")
    exit()


# Initialize OpenCV’s fast Haar Cascade face detector
# This is a good general-purpose face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Initialize webcam
print("🎥 Initializing webcam...")
# Use CAP_AVFOUNDATION for better compatibility on macOS
cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION) 

if not cap.isOpened():
    # Fallback to default backend if AVFOUNDATION fails
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot access camera. Please check camera index (0) or permissions.")
        exit()

# Warm-up model to prevent first-frame lag
# Input size MUST match the model's expected shape (100, 100, 3)
dummy = np.zeros((1, MODEL_INPUT_SIZE[0], MODEL_INPUT_SIZE[1], 3))
model.predict(dummy, verbose=0) 

print("✅ Camera ready. Press 'q' to quit.")

frame_count = 0
faces = [] # Store last known face detections

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to capture frame.")
        break
    
    # Original frame size is often large, resize for faster processing
    frame = cv2.resize(frame, (640, 480))
    # Haar Cascade requires grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Model prediction requires RGB (though the trained model uses BGR-like data, 
    # it's usually best to stick to one convention. The data generator handles this.)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) 

    frame_count += 1

    # Detect faces every N frames for speed and stability
    if frame_count % 5 == 0: # Increased to 5 for high-res faces/slower systems
        faces = face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, # Increased minNeighbors for fewer false positives
            minSize=(30, 30)
        )

    # Process each detected face
    for (x, y, w, h) in faces:
        # Extract face crop
        # Use rgb_frame for consistent preprocessing
        face_crop = rgb_frame[y:y+h, x:x+w] 

        try:
            # Preprocess for model
            # 1. Resize to MODEL_INPUT_SIZE (Crucial fix: was 224x224)
            face_resized = cv2.resize(face_crop, MODEL_INPUT_SIZE) 
            # 2. Normalize to 0-1
            face_array = np.array(face_resized) / 255.0
            # 3. Add batch dimension
            face_array = np.expand_dims(face_array, axis=0) 

            # Predict - output is a single probability P(mask)
            preds = model.predict(face_array, verbose=0)[0]
            mask_prob = preds[0] # The single probability for 'mask'
            withoutMask_prob = 1 - mask_prob
            
            # --- Detection Logic (Crucial Fix) ---
            if mask_prob > CONFIDENCE_THRESHOLD:
                label = f"Mask ({mask_prob*100:.1f}%)"
                color = (0, 255, 0) # Green
            elif withoutMask_prob > CONFIDENCE_THRESHOLD:
                label = f"No Mask ({withoutMask_prob*100:.1f}%)"
                color = (0, 0, 255) # Red
            else:
                label = "Uncertain"
                color = (0, 255, 255) # Yellow

            # Draw label and rectangle on the original BGR frame
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label, (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        except Exception as e:
            # Handle cases where face cropping fails (e.g., at frame edges)
            # print(f"⚠️ Face processing error: {e}") 
            # Suppression of this print for cleaner real-time output
            pass

    cv2.imshow("😷 Face Mask Detection (Press 'q' to Quit)", frame)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("🛑 Exiting...")
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Camera released and windows closed.")