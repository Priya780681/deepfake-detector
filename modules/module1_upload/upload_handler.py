# modules/module1_upload/upload_handler.py
"""
Image Upload Module
Handles user image uploads, saving files securely
"""

import os
import uuid
from datetime import datetime
from werkzeug.utils import secure_filename
from .validators import validate_file

# Configuration
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB

def handle_upload(file):
    """
    Handle user uploaded image
    
    Args:
        file: File object from Flask request
        
    Returns:
        dict: {
            'success': bool,
            'filename': str,
            'filepath': str,
            'message': str,
            'details': dict (optional)
        }
    """
    try:
        # Step 1: Validate file
        is_valid, message, details = validate_file(file)
        
        if not is_valid:
            return {
                'success': False,
                'message': message,
                'details': details
            }
        
        # Step 2: Create upload folder if not exists
        os.makedirs(UPLOAD_FOLDER, exist_ok=True)
        
        # Step 3: Generate unique filename
        original_filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        unique_id = str(uuid.uuid4())[:8]
        
        # Get extension
        ext = original_filename.rsplit('.', 1)[1].lower() if '.' in original_filename else 'jpg'
        
        # New filename: timestamp_uniqueid.extension
        new_filename = f"{timestamp}_{unique_id}.{ext}"
        filepath = os.path.join(UPLOAD_FOLDER, new_filename)
        
        # Step 4: Save file
        file.save(filepath)
        
        # Step 5: Return success response
        return {
            'success': True,
            'filename': new_filename,
            'original_filename': original_filename,
            'filepath': filepath,
            'message': 'File uploaded successfully',
            'details': {
                'size': details.get('size') if details else None,
                'width': details.get('width') if details else None,
                'height': details.get('height') if details else None,
                'format': details.get('format') if details else None
            }
        }
        
    except Exception as e:
        return {
            'success': False,
            'message': f'Upload failed: {str(e)}',
            'details': None
        }

def delete_old_files(hours=24):
    """
    Delete files older than specified hours
    Call this periodically to clean up
    """
    import time
    
    now = time.time()
    cutoff = now - (hours * 3600)
    
    for filename in os.listdir(UPLOAD_FOLDER):
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        if os.path.isfile(filepath):
            file_time = os.path.getmtime(filepath)
            if file_time < cutoff:
                os.remove(filepath)
                print(f"Deleted old file: {filename}")