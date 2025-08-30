import os
import cv2
import numpy as np
from keras.models import load_model
from PIL import Image

# Load trained model
model = load_model("RealFakeImage10Epochs.h5")

# Path to prediction folder
pred_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pred")

# Check if folder exists
if not os.path.exists(pred_dir):
    raise FileNotFoundError(f" Prediction folder not found: {pred_dir}")

# Loop through all files in pred/
for file_name in os.listdir(pred_dir):
    file_path = os.path.join(pred_dir, file_name)

    if file_name.lower().endswith((".jpg", ".jpeg", ".png")):
        # Read and preprocess
        image = cv2.imread(file_path)
        if image is None:
            print(f" Skipping {file_name}, could not read image.")
            continue

        img = Image.fromarray(image, "RGB")
        img = img.resize((64, 64))
        img = np.array(img)
        input_img = np.expand_dims(img, axis=0) / 255.0  # normalize

        # Predict
        result = model.predict(input_img)
        predicted_class = np.argmax(result, axis=1)[0]

        # Output
        if predicted_class == 0:
            print(f"{file_name} → Real")
        else:
            print(f"{file_name} → Fake")
