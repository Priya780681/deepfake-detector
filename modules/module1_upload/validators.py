# modules/module1_upload/validators.py
"""
File Validation Module
Validates file type, size, and image integrity
"""

import os
from PIL import Image
from werkzeug.utils import secure_filename

# Configuration
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB
MIN_DIMENSION = 224  # Minimum 224x224 pixels
MAX_DIMENSION = 4000  # Maximum 4000x4000 pixels

def validate_file(file):
    """
    Complete file validation
    
    Args:
        file: File object from Flask request
        
    Returns:
        tuple: (is_valid: bool, message: str, details: dict)
    """
    # Check 1: File exists
    if not file:
        return False, "No file uploaded", None
    
    # Check 2: Filename not empty
    if file.filename == '':
        return False, "No file selected", None
    
    # Check 3: File extension
    filename = secure_filename(file.filename)
    if '.' not in filename:
        return False, "File has no extension", None
    
    ext = filename.rsplit('.', 1)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return False, f"Invalid file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}", {
            'extension': ext,
            'allowed': list(ALLOWED_EXTENSIONS)
        }
    
    # Check 4: File size
    file.seek(0, os.SEEK_END)
    size = file.tell()
    file.seek(0)
    
    if size > MAX_FILE_SIZE:
        return False, f"File too large. Max size: {MAX_FILE_SIZE//(1024*1024)}MB", {
            'size_mb': size/(1024*1024),
            'max_size_mb': MAX_FILE_SIZE/(1024*1024)
        }
    
    if size < 1024:  # 1KB minimum
        return False, "File too small. Min size: 1KB", {
            'size_kb': size/1024
        }
    
    # Check 5: Image integrity and dimensions
    try:
        # Verify it's an image
        img = Image.open(file)
        img.verify()  # This checks if it's a valid image
        file.seek(0)  # Reset after verify
        
        # Reopen to get dimensions
        img = Image.open(file)
        width, height = img.size
        format_type = img.format
        
        # Check dimensions
        if width < MIN_DIMENSION or height < MIN_DIMENSION:
            return False, f"Image too small. Minimum {MIN_DIMENSION}x{MIN_DIMENSION} pixels", {
                'width': width,
                'height': height,
                'min_dimension': MIN_DIMENSION
            }
        
        if width > MAX_DIMENSION or height > MAX_DIMENSION:
            return False, f"Image too large. Maximum {MAX_DIMENSION}x{MAX_DIMENSION} pixels", {
                'width': width,
                'height': height,
                'max_dimension': MAX_DIMENSION
            }
        
        # Check aspect ratio (optional - warn but don't reject)
        aspect_ratio = width / height
        if aspect_ratio > 3 or aspect_ratio < 0.33:
            print(f"Warning: Extreme aspect ratio: {aspect_ratio:.2f}")
        
        file.seek(0)
        
        # All checks passed
        return True, "Valid file", {
            'filename': filename,
            'size': size,
            'size_mb': size/(1024*1024),
            'width': width,
            'height': height,
            'format': format_type,
            'aspect_ratio': aspect_ratio
        }
        
    except Exception as e:
        return False, f"Corrupted or invalid image: {str(e)}", {
            'error': str(e)
        }

def get_file_info(filepath):
    """
    Get information about an uploaded file
    """
    try:
        with Image.open(filepath) as img:
            width, height = img.size
            size = os.path.getsize(filepath)
            
            return {
                'filename': os.path.basename(filepath),
                'size': size,
                'size_mb': size/(1024*1024),
                'width': width,
                'height': height,
                'format': img.format,
                'mode': img.mode
            }
    except Exception as e:
        return {'error': str(e)}