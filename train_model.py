from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import os

# --- Configuration ---
IMAGE_SIZE = (100, 100)
BATCH_SIZE = 32
MODEL_PATH = 'model/mask_detector_model.h5'

# Create model directory if it doesn't exist
os.makedirs('model', exist_ok=True)

# Data setup
train_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    # Adding minor augmentation for better generalization
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)

# 🚨 CRUCIAL FIX: Explicitly define the class order.
# This ensures 'without_mask' is class 0 and 'with_mask' is class 1.
# The model's single output P will thus be P(with_mask).
TARGET_CLASSES = ['without_mask', 'with_mask'] 

train_generator = train_datagen.flow_from_directory(
    'dataset/',
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='training',
    classes=TARGET_CLASSES) # <--- FIX APPLIED HERE

val_generator = train_datagen.flow_from_directory(
    'dataset/',
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    subset='validation',
    classes=TARGET_CLASSES) # <--- FIX APPLIED HERE

# Model
model = Sequential([
    # Input shape matches the target_size
    Conv2D(32, (3,3), activation='relu', input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    # Single output neuron with sigmoid for binary classification
    Dense(1, activation='sigmoid')
])

model.compile(optimizer=Adam(learning_rate=0.0001), loss='binary_crossentropy', metrics=['accuracy'])

print("🚀 Starting model training...")
# Train
model.fit(
    train_generator,
    epochs=10,
    validation_data=val_generator,
    # Use steps per epoch for clean end of epoch
    steps_per_epoch=train_generator.samples // BATCH_SIZE,
    validation_steps=val_generator.samples // BATCH_SIZE
)

# Save model
model.save(MODEL_PATH)

print(f"✅ Model trained and saved in '{MODEL_PATH}'")