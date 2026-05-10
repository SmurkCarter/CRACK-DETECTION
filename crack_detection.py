import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

# ==========================================
# SETTINGS
# ==========================================
dataset_path = r"C:\Users\User\Downloads\archive"
IMG_SIZE = 227
BATCH_SIZE = 32
EPOCHS = 5

# ==========================================
# STEP 1 & 2: DATA GENERATOR (RAM SAFE)
# ==========================================
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_generator = datagen.flow_from_directory(
    dataset_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training'
)

val_generator = datagen.flow_from_directory(
    dataset_path,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation'
)

print("\nDataset Loaded Successfully Using Generator!")

# ==========================================
# STEP 3 & 4: HYBRID MEDIAN FILTER FUNCTION
# ==========================================
def hybrid_median_filter(image):
    """
    Apply two median filters and combine them
    """
    image = (image * 255).astype(np.uint8)

    median3 = cv2.medianBlur(image, 3)
    median5 = cv2.medianBlur(image, 5)

    hybrid = cv2.addWeighted(median3, 0.5, median5, 0.5, 0)

    return hybrid / 255.0


# ==========================================
# CUSTOM GENERATOR WITH FILTERING
# ==========================================
def filtered_generator(generator):
    while True:
        images, labels = next(generator)
        filtered_images = []

        for img in images:
            filtered_img = hybrid_median_filter(img)
            filtered_images.append(filtered_img)

        yield np.array(filtered_images), labels


train_filtered = filtered_generator(train_generator)
val_filtered = filtered_generator(val_generator)

# ==========================================
# STEP 6: CNN MODEL
# ==========================================
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ==========================================
# STEP 7: TRAIN MODEL
# ==========================================
history = model.fit(
    train_filtered,
    steps_per_epoch=len(train_generator),
    validation_data=val_filtered,
    validation_steps=len(val_generator),
    epochs=EPOCHS
)

# ==========================================
# SAVE MODEL
# ==========================================
model.save("hybrid_crack_model.h5")

print("\nModel Training Complete & Saved!")

# ==========================================
# STEP 8: MODEL EVALUATION
# ==========================================
loss, accuracy = model.evaluate(val_filtered, steps=len(val_generator))

print("\nValidation Accuracy:", accuracy)

# Get predictions
val_generator.reset()
predictions = model.predict(val_filtered, steps=len(val_generator))
predicted_classes = (predictions > 0.5).astype("int32")

true_classes = val_generator.classes

print("\nClassification Report:")
print(classification_report(true_classes, predicted_classes))

print("\nConfusion Matrix:")
print(confusion_matrix(true_classes, predicted_classes))