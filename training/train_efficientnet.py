# training/train_efficientnet.py
"""
EfficientNet Model Training Script
Uses transfer learning with EfficientNet for deepfake detection
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import numpy as np
import os

# Configuration
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.0001  # Lower learning rate for fine-tuning

def create_efficientnet_model():
    """
    Create EfficientNet model with transfer learning
    """
    # Load pre-trained EfficientNet (without top layers)
    base_model = EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    
    # Freeze base model layers initially
    base_model.trainable = False
    
    # Add custom layers on top
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    model = models.Model(inputs, outputs)
    
    return model, base_model

def create_efficientnet_model_finetune():
    """
    Create EfficientNet model with fine-tuning capability
    """
    # Load pre-trained EfficientNet
    base_model = EfficientNetB0(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    
    # Unfreeze some top layers for fine-tuning
    base_model.trainable = True
    
    # Freeze early layers (first 100 layers)
    for layer in base_model.layers[:100]:
        layer.trainable = False
    
    # Add custom layers
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=True)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    model = models.Model(inputs, outputs)
    
    return model, base_model

def train_efficientnet_model(train_dir, val_dir, save_path='modules/module4_detection_model/models/efficientnet_model.h5'):
    """
    Train EfficientNet model
    """
    print("="*50)
    print("TRAINING EFFICIENTNET MODEL FOR DEEPFAKE DETECTION")
    print("="*50)
    
    # Phase 1: Train only the top layers
    print("\n📌 PHASE 1: Training top layers...")
    model, base_model = create_efficientnet_model()
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    
    # Data generators
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2
    )
    
    val_datagen = ImageDataGenerator(rescale=1./255)
    
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        classes=['real', 'fake']
    )
    
    val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        classes=['real', 'fake']
    )
    
    # Callbacks
    callbacks = [
        ModelCheckpoint(
            save_path.replace('.h5', '_phase1.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max'
        ),
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3)
    ]
    
    # Train phase 1
    history1 = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // BATCH_SIZE,
        epochs=10,
        validation_data=val_generator,
        validation_steps=val_generator.samples // BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )
    
    # Phase 2: Fine-tuning
    print("\n📌 PHASE 2: Fine-tuning entire model...")
    
    # Create fine-tuning model
    model_finetune, base_model = create_efficientnet_model_finetune()
    
    # Copy weights from phase 1
    model_finetune.set_weights(model.get_weights())
    
    # Compile with lower learning rate
    model_finetune.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE / 10),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    
    # Callbacks for phase 2
    callbacks2 = [
        ModelCheckpoint(
            save_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max'
        ),
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7)
    ]
    
    # Train phase 2
    history2 = model_finetune.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // BATCH_SIZE,
        epochs=20,
        validation_data=val_generator,
        validation_steps=val_generator.samples // BATCH_SIZE,
        callbacks=callbacks2,
        verbose=1
    )
    
    # Save final model
    model_finetune.save(save_path)
    print(f"✓ EfficientNet model saved to {save_path}")
    
    # Evaluate
    evaluate_model(model_finetune, val_generator)
    
    return model_finetune, (history1, history2)

def evaluate_model(model, val_generator):
    """
    Evaluate model performance
    """
    print("\n" + "="*50)
    print("MODEL EVALUATION")
    print("="*50)
    
    # Get predictions
    val_generator.reset()
    predictions = model.predict(val_generator, verbose=1)
    predicted_classes = (predictions > 0.5).astype(int).flatten()
    true_classes = val_generator.classes
    
    # Calculate metrics
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    
    accuracy = accuracy_score(true_classes, predicted_classes)
    precision = precision_score(true_classes, predicted_classes)
    recall = recall_score(true_classes, predicted_classes)
    f1 = f1_score(true_classes, predicted_classes)
    
    print(f"\nAccuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(true_classes, predicted_classes)
    print(f"\nConfusion Matrix:")
    print(f"              Predicted")
    print(f"              REAL  FAKE")
    print(f"Actual REAL   {cm[0,0]:5d}  {cm[0,1]:5d}")
    print(f"       FAKE   {cm[1,0]:5d}  {cm[1,1]:5d}")

if __name__ == "__main__":
    train_dir = "data/train"
    val_dir = "data/validation"
    
    if os.path.exists(train_dir):
        train_efficientnet_model(train_dir, val_dir)
    else:
        print("Please create data folders")