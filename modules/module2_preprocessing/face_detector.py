# modules/module2_preprocessing/face_detector.py
"""
Face Detection Module
Detects and extracts faces from images
"""

import cv2
import numpy as np

# Load pre-trained face detector
try:
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_eye.xml'
    )
    FACE_CASCADE_LOADED = True
except:
    FACE_CASCADE_LOADED = False
    print("Warning: Face cascade not loaded. Face detection disabled.")

def detect_face(image, min_face_size=(50, 50)):
    """
    Detect face in image
    
    Args:
        image: RGB image array
        min_face_size: Minimum face size to detect
        
    Returns:
        Cropped face image or None
    """
    if not FACE_CASCADE_LOADED:
        return None
    
    try:
        # Convert to grayscale for detection
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=min_face_size
        )
        
        if len(faces) == 0:
            return None
        
        # Get the largest face (first one)
        x, y, w, h = faces[0]
        
        # Add margin (20% on each side)
        margin_x = int(w * 0.2)
        margin_y = int(h * 0.2)
        
        x = max(0, x - margin_x)
        y = max(0, y - margin_y)
        w = min(image.shape[1] - x, w + 2*margin_x)
        h = min(image.shape[0] - y, h + 2*margin_y)
        
        # Crop face
        face = image[y:y+h, x:x+w]
        
        return face
        
    except Exception as e:
        print(f"Error in face detection: {e}")
        return None

def extract_face_region(image, return_landmarks=False):
    """
    Extract face region with optional landmarks
    
    Args:
        image: Input image
        return_landmarks: Whether to return eye positions
        
    Returns:
        Face region or (face, landmarks) tuple
    """
    if not FACE_CASCADE_LOADED:
        return None if not return_landmarks else (None, None)
    
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) == 0:
            return None if not return_landmarks else (None, None)
        
        # Get first face
        (x, y, w, h) = faces[0]
        face_region = image[y:y+h, x:x+w]
        
        if not return_landmarks:
            return face_region
        
        # Detect eyes for landmarks
        roi_gray = gray[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray)
        
        landmarks = {
            'face_bbox': (x, y, w, h),
            'eyes': eyes.tolist() if len(eyes) > 0 else []
        }
        
        return face_region, landmarks
        
    except Exception as e:
        print(f"Error extracting face: {e}")
        return None if not return_landmarks else (None, None)

def has_face(image, min_confidence=0.5):
    """
    Check if image contains a face
    
    Returns:
        bool: True if face detected
    """
    face = detect_face(image)
    return face is not None

def get_face_count(image):
    """
    Get number of faces in image
    """
    if not FACE_CASCADE_LOADED:
        return 0
    
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    return len(faces)