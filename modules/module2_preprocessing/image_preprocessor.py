# modules/module2_preprocessing/image_preprocessor.py
"""
Image Preprocessing Module
Resizes, normalizes, and prepares images for model input
"""

import cv2
import numpy as np
from PIL import Image
from .face_detector import detect_face

# Configuration
TARGET_SIZE = (224, 224)  # Standard input size for most models
MEAN = [0.485, 0.456, 0.406]  # ImageNet mean
STD = [0.229, 0.224, 0.225]   # ImageNet std

def preprocess_image(image_path, target_size=TARGET_SIZE, use_face_detection=True, normalize=True):
    """
    Complete image preprocessing pipeline
    
    Args:
        image_path: Path to image file
        target_size: Tuple (width, height) for resizing
        use_face_detection: Whether to detect and crop face
        normalize: Whether to normalize pixel values
        
    Returns:
        numpy array: Preprocessed image ready for model
    """
    try:
        # Step 1: Read image
        img = cv2.imread(image_path)
        if img is None:
            # Try with PIL if OpenCV fails
            pil_img = Image.open(image_path)
            img = np.array(pil_img)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        
        # Step 2: Convert BGR to RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Step 3: Face detection (optional)
        if use_face_detection:
            face = detect_face(img_rgb)
            if face is not None:
                img_rgb = face
        
        # Step 4: Resize
        img_resized = cv2.resize(img_rgb, target_size)
        
        # Step 5: Convert to float32
        img_float = img_resized.astype('float32')
        
        # Step 6: Normalize (if requested)
        if normalize:
            img_normalized = normalize_image(img_float)
        else:
            img_normalized = img_float / 255.0
        
        # Step 7: Add batch dimension
        img_batch = np.expand_dims(img_normalized, axis=0)
        
        return img_batch
        
    except Exception as e:
        print(f"Error in preprocess_image: {e}")
        # Return a blank image as fallback
        blank = np.zeros((1, target_size[0], target_size[1], 3), dtype='float32')
        return blank

def normalize_image(img, method='simple'):
    """
    Normalize image pixel values
    
    Args:
        img: Input image array
        method: 'simple' (0-1) or 'imagenet' (mean/std)
    """
    if method == 'simple':
        # Simple 0-1 normalization
        return img / 255.0
    
    elif method == 'imagenet':
        # ImageNet normalization
        for i in range(3):
            img[:, :, i] = (img[:, :, i] / 255.0 - MEAN[i]) / STD[i]
        return img
    
    else:
        return img / 255.0

def resize_with_aspect_ratio(image, target_size):
    """
    Resize while maintaining aspect ratio
    """
    h, w = image.shape[:2]
    target_h, target_w = target_size
    
    # Calculate aspect ratios
    aspect = w / h
    target_aspect = target_w / target_h
    
    if aspect > target_aspect:
        # Image is wider
        new_w = target_w
        new_h = int(target_w / aspect)
    else:
        # Image is taller
        new_h = target_h
        new_w = int(target_h * aspect)
    
    # Resize
    resized = cv2.resize(image, (new_w, new_h))
    
    # Create blank canvas
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    
    # Paste resized image
    y_offset = (target_h - new_h) // 2
    x_offset = (target_w - new_w) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    
    return canvas

def augment_image(image):
    """
    Apply data augmentation (useful for training)
    """
    augmented = []
    
    # Original
    augmented.append(image)
    
    # Horizontal flip
    augmented.append(cv2.flip(image, 1))
    
    # Small rotations
    h, w = image.shape[:2]
    center = (w//2, h//2)
    
    for angle in [-10, 10]:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h))
        augmented.append(rotated)
    
    # Brightness adjustment
    bright = cv2.convertScaleAbs(image, alpha=1.2, beta=20)
    augmented.append(bright)
    
    return augmented