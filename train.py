import cv2
import os
import numpy as np
from PIL import Image
import tensorflow as tf
from sklearn.model_selection import train_test_split
from keras.utils import normalize, to_categorical
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Activation, Dropout, Flatten, Dense

# Base project path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  
image_directory = os.path.join(BASE_DIR, "datasets")

real_path = os.path.join(image_directory, "real")
fake_path = os.path.join(image_directory, "fake")

# Check folders 
if not os.path.exists(real_path):
    raise FileNotFoundError(f" Real folder not found: {real_path}")
if not os.path.exists(fake_path):
    raise FileNotFoundError(f" Fake folder not found: {fake_path}")

real_images = os.listdir(real_path)
fake_images = os.listdir(fake_path)

dataset = []
label = []
INPUT_SIZE = 64  # resize images to 64x64

# Real Images (label 0)
for image_name in real_images:
    if image_name.lower().endswith(('jpg', 'jpeg', 'png')):
        image = cv2.imread(os.path.join(real_path, image_name))
        if image is not None:
            image = Image.fromarray(image, 'RGB')
            image = image.resize((INPUT_SIZE, INPUT_SIZE))
            dataset.append(np.array(image))
            label.append(0)

# Fake Images (label 1)
for image_name in fake_images:
    if image_name.lower().endswith(('jpg', 'jpeg', 'png')):
        image = cv2.imread(os.path.join(fake_path, image_name))
        if image is not None:
            image = Image.fromarray(image, 'RGB')
            image = image.resize((INPUT_SIZE, INPUT_SIZE))
            dataset.append(np.array(image))
            label.append(1)

# Convert to Numpy Arrays
dataset = np.array(dataset)
label = np.array(label)

# Train-test split
x_train, x_test, y_train, y_test = train_test_split(dataset, label, test_size=0.2, random_state=0)

# Normalize pixel values (0–1)
x_train = normalize(x_train, axis=1)
x_test = normalize(x_test, axis=1)

# One-hot encode labels
y_train = to_categorical(y_train, num_classes=2)
y_test = to_categorical(y_test, num_classes=2)

# Build CNN Model 
model = Sequential()
model.add(Conv2D(32, (3, 3), input_shape=(INPUT_SIZE, INPUT_SIZE, 3)))
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(32, (3, 3), kernel_initializer='he_uniform'))
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Conv2D(64, (3, 3), kernel_initializer='he_uniform'))
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Flatten())
model.add(Dense(64))
model.add(Activation('relu'))
model.add(Dropout(0.5))
model.add(Dense(2))
model.add(Activation('softmax'))

# Compile
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train
model.fit(
    x_train, y_train,
    batch_size=16,
    verbose=1,
    epochs=10,
    validation_data=(x_test, y_test),
    shuffle=False
)

# Save model
model.save("RealFakeImage10Epochs.h5")
print("✅ Model trained and saved as RealFakeImage10Epochs.h5")
