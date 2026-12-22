import tensorflow as tf
from tensorflow.keras import layers, models, preprocessing
import cv2
import numpy as np
import os

def load_images(image_dir, img_size=(224, 224)):
    images = []
    labels = []
    for label, class_name in enumerate(['normal', 'anomalous']):
        class_dir = os.path.join(image_dir, class_name)
        if os.path.exists(class_dir):
            for img_name in os.listdir(class_dir):
                img_path = os.path.join(class_dir, img_name)
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.resize(img, img_size)
                    images.append(img)
                    labels.append(label)
    return np.array(images), np.array(labels)

# Load training data
image_dir = "training_data"
X, y = load_images(image_dir)
y = y.astype('float32')

# Build and train model
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train
model.fit(X, y, epochs=10, batch_size=32, validation_split=0.2)

# Save model
os.makedirs("ai_models", exist_ok=True)
model.save("ai_models/cnn_model.h5")
print("Model saved successfully.")