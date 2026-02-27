# training/train_xception.py
"""
Xception Model Training Script
Xception architecture for deepfake detection (proven best for deepfakes)
"""

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import Xception
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import numpy as np
import os

# Configuration
IMG_SIZE = 299  # Xception expects 299x299
BATCH_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 0.0001

def create_xception_model():
    """
    Create Xception model for deepfake detection
    Xception is particularly good at detecting deepfakes
    """
    # Load pre-trained Xception
    base_model = Xception(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    
    # Freeze base model
    base_model.trainable = False
    
    # Add custom layers
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    model = models.Model(inputs, outputs)
    
    return model, base_model

def create_xception_finetune_model():
    """
    Create Xception model with fine-tuning
    """
    base_model = Xception(
        weights='imagenet',
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    
    # Unfreeze top layers for fine-tuning
    base_model.trainable = True
    
    # Freeze early layers (first 100)
    for layer in base_model.layers[:100]:
        layer.trainable = False
    
    # Add custom layers
    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs, training=True)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    outputs = layers.Dense(1, activation='sigmoid')(x)
    
    model = models.Model(inputs, outputs)
    
    return model, base_model

def create_data_generators(train_dir, val_dir):
    """
    Create data generators with augmentation specific for Xception
    """
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=30,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode='reflect',
        brightness_range=[0.8, 1.2]
    )
    
    val_datagen = ImageDataGenerator(rescale=1./255)
    
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        classes=['real', 'fake'],
        shuffle=True
    )
    
    val_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='binary',
        classes=['real', 'fake'],
        shuffle=False
    )
    
    return train_generator, val_generator

def train_xception_model(train_dir, val_dir, save_path='modules/module4_detection_model/models/xception_model.h5'):
    """
    Train Xception model
    """
    print("="*50)
    print("TRAINING XCEPTION MODEL FOR DEEPFAKE DETECTION")
    print("="*50)
    print("Xception is known to be one of the best architectures for deepfake detection")
    
    # Create data generators
    train_generator, val_generator = create_data_generators(train_dir, val_dir)
    
    # Phase 1: Train top layers
    print("\n📌 PHASE 1: Training top layers...")
    model, base_model = create_xception_model()
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(), tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    
    # Callbacks
    callbacks = [
        ModelCheckpoint(
            save_path.replace('.h5', '_phase1.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1)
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
    model_finetune, base_model = create_xception_finetune_model()
    
    # Copy weights from phase 1
    for i, layer in enumerate(model.layers):
        if i < len(model_finetune.layers):
            try:
                model_finetune.layers[i].set_weights(layer.get_weights())
            except:
                pass
    
    # Compile with very low learning rate
    model_finetune.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE / 10),
        loss='binary_crossentropy',
        metrics=['accuracy', tf.keras.metrics.AUC(), tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
    )
    
    # Callbacks for phase 2
    callbacks2 = [
        ModelCheckpoint(
            save_path,
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        ),
        EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-8, verbose=1)
    ]
    
    # Train phase 2
    history2 = model_finetune.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // BATCH_SIZE,
        epochs=30,
        validation_data=val_generator,
        validation_steps=val_generator.samples // BATCH_SIZE,
        callbacks=callbacks2,
        verbose=1
    )
    
    # Save final model
    model_finetune.save(save_path)
    print(f"\n✓ Xception model saved to {save_path}")
    
    # Evaluate
    evaluate_model(model_finetune, val_generator)
    
    return model_finetune, (history1, history2)

def evaluate_model(model, val_generator):
    """
    Comprehensive model evaluation
    """
    print("\n" + "="*60)
    print("FINAL MODEL EVALUATION")
    print("="*60)
    
    # Reset generator
    val_generator.reset()
    
    # Get predictions
    predictions = model.predict(val_generator, verbose=1)
    predicted_classes = (predictions > 0.5).astype(int).flatten()
    true_classes = val_generator.classes
    
    # Calculate metrics
    from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                                f1_score, confusion_matrix, roc_auc_score,
                                classification_report)
    
    accuracy = accuracy_score(true_classes, predicted_classes)
    precision = precision_score(true_classes, predicted_classes)
    recall = recall_score(true_classes, predicted_classes)
    f1 = f1_score(true_classes, predicted_classes)
    auc = roc_auc_score(true_classes, predictions)
    
    print(f"\n{'='*30}")
    print("PERFORMANCE METRICS")
    print(f"{'='*30}")
    print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"F1-Score:  {f1:.4f}")
    print(f"AUC-ROC:   {auc:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(true_classes, predicted_classes)
    print(f"\n{'='*30}")
    print("CONFUSION MATRIX")
    print(f"{'='*30}")
    print(f"              Predicted")
    print(f"              REAL    FAKE")
    print(f"Actual REAL   {cm[0,0]:6d}   {cm[0,1]:6d}")
    print(f"       FAKE   {cm[1,0]:6d}   {cm[1,1]:6d}")
    
    # Classification report
    print(f"\n{'='*30}")
    print("CLASSIFICATION REPORT")
    print(f"{'='*30}")
    print(classification_report(true_classes, predicted_classes, 
                               target_names=['REAL', 'FAKE']))
    
    # Calculate additional metrics
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    print(f"\nAdditional Metrics:")
    print(f"Specificity: {specificity:.4f} (True Negative Rate)")
    print(f"False Positive Rate: {fp/(fp+tn):.4f}")
    print(f"False Negative Rate: {fn/(fn+tp):.4f}")

def create_sample_predictions(model, num_samples=5):
    """
    Create sample predictions for testing
    """
    # This would need test images - placeholder for now
    print("\nSample predictions would be shown here")
    pass

if __name__ == "__main__":
    train_dir = "data/train"
    val_dir = "data/validation"
    
    # Check if directories exist
    if not os.path.exists(train_dir):
        print(f"Error: Training directory '{train_dir}' not found!")
        print("\nPlease create the following folder structure:")
        print("  data/")
        print("  ├── train/")
        print("  │   ├── real/     (place real images here)")
        print("  │   └── fake/     (place fake images here)")
        print("  └── validation/")
        print("      ├── real/     (place validation real images here)")
        print("      └── fake/     (place validation fake images here)")
        exit(1)
    
    if not os.path.exists(val_dir):
        print(f"Error: Validation directory '{val_dir}' not found!")
        exit(1)
    
    # Train model
    model, history = train_xception_model(train_dir, val_dir)