# utils/file_utils.py
"""
File Utility Functions
Handles file operations, cleanup, and management
"""

import os
import shutil
import time
import hashlib
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from PIL import Image
import logging

# Configure logger
logger = logging.getLogger(__name__)

# Constants
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'gif'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB
UPLOAD_FOLDER = 'static/uploads'

def ensure_dir_exists(directory_path):
    """
    Ensure directory exists, create if it doesn't
    
    Args:
        directory_path: Path to directory
        
    Returns:
        bool: True if directory exists/created, False otherwise
    """
    try:
        os.makedirs(directory_path, exist_ok=True)
        logger.info(f"✅ Directory ensured: {directory_path}")
        return True
    except Exception as e:
        logger.error(f"❌ Failed to create directory {directory_path}: {e}")
        return False

def safe_file_delete(file_path):
    """
    Safely delete a file if it exists
    
    Args:
        file_path: Path to file to delete
        
    Returns:
        bool: True if deleted or doesn't exist, False on error
    """
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
            logger.info(f"✅ Deleted file: {file_path}")
        return True
    except Exception as e:
        logger.error(f"❌ Failed to delete {file_path}: {e}")
        return False

def get_file_info(file_path):
    """
    Get detailed information about a file
    
    Args:
        file_path: Path to file
        
    Returns:
        dict: File information or None if error
    """
    try:
        if not os.path.exists(file_path):
            logger.warning(f"⚠️ File not found: {file_path}")
            return None
        
        stat = os.stat(file_path)
        file_info = {
            'path': file_path,
            'filename': os.path.basename(file_path),
            'size': stat.st_size,
            'size_str': get_file_size_str(stat.st_size),
            'created': datetime.fromtimestamp(stat.st_ctime),
            'modified': datetime.fromtimestamp(stat.st_mtime),
            'extension': os.path.splitext(file_path)[1].lower(),
            'is_image': is_image_file(file_path)
        }
        
        # If it's an image, get dimensions
        if file_info['is_image']:
            try:
                with Image.open(file_path) as img:
                    file_info['width'], file_info['height'] = img.size
                    file_info['format'] = img.format
            except:
                file_info['width'] = file_info['height'] = None
                file_info['format'] = None
        
        return file_info
        
    except Exception as e:
        logger.error(f"❌ Error getting file info for {file_path}: {e}")
        return None

def cleanup_old_files(folder_path, hours=24, pattern=None):
    """
    Delete files older than specified hours
    
    Args:
        folder_path: Folder to clean up
        hours: Age threshold in hours
        pattern: Optional file pattern (e.g., '*.jpg')
        
    Returns:
        int: Number of files deleted
    """
    try:
        if not os.path.exists(folder_path):
            logger.warning(f"⚠️ Folder not found: {folder_path}")
            return 0
        
        now = time.time()
        cutoff = now - (hours * 3600)
        deleted_count = 0
        
        for filename in os.listdir(folder_path):
            file_path = os.path.join(folder_path, filename)
            
            # Skip if pattern doesn't match
            if pattern and not filename.endswith(pattern):
                continue
            
            # Skip directories
            if not os.path.isfile(file_path):
                continue
            
            # Check age
            file_time = os.path.getmtime(file_path)
            if file_time < cutoff:
                os.remove(file_path)
                deleted_count += 1
                logger.info(f"🗑️ Deleted old file: {filename}")
        
        logger.info(f"✅ Cleaned up {deleted_count} files from {folder_path}")
        return deleted_count
        
    except Exception as e:
        logger.error(f"❌ Error cleaning up {folder_path}: {e}")
        return 0

def get_file_size_str(size_bytes):
    """
    Convert file size to human-readable string
    
    Args:
        size_bytes: File size in bytes
        
    Returns:
        str: Human-readable size (e.g., "2.5 MB")
    """
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes/1024:.1f} KB"
    elif size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes/(1024*1024):.1f} MB"
    else:
        return f"{size_bytes/(1024*1024*1024):.1f} GB"

def is_allowed_file(filename, allowed_extensions=None):
    """
    Check if file has allowed extension
    
    Args:
        filename: Name of file
        allowed_extensions: Set of allowed extensions
        
    Returns:
        bool: True if allowed
    """
    if allowed_extensions is None:
        allowed_extensions = ALLOWED_EXTENSIONS
    
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in allowed_extensions

def is_image_file(file_path):
    """
    Check if file is an image
    
    Args:
        file_path: Path to file
        
    Returns:
        bool: True if image
    """
    image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp'}
    ext = os.path.splitext(file_path)[1].lower()
    return ext in image_extensions

def generate_unique_filename(original_filename):
    """
    Generate unique filename using timestamp and UUID
    
    Args:
        original_filename: Original filename
        
    Returns:
        str: Unique filename
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    unique_id = str(uuid.uuid4())[:8]
    
    # Get extension
    if '.' in original_filename:
        ext = original_filename.rsplit('.', 1)[1].lower()
        return f"{timestamp}_{unique_id}.{ext}"
    else:
        return f"{timestamp}_{unique_id}"

def save_uploaded_file(file, upload_folder=UPLOAD_FOLDER):
    """
    Save uploaded file with unique name
    
    Args:
        file: File object from Flask
        upload_folder: Folder to save to
        
    Returns:
        dict: {
            'success': bool,
            'filename': str,
            'filepath': str,
            'size': int,
            'error': str (if failed)
        }
    """
    try:
        # Ensure upload folder exists
        ensure_dir_exists(upload_folder)
        
        # Generate unique filename
        filename = generate_unique_filename(file.filename)
        filepath = os.path.join(upload_folder, filename)
        
        # Save file
        file.save(filepath)
        
        # Get file size
        size = os.path.getsize(filepath)
        
        logger.info(f"✅ File saved: {filename} ({get_file_size_str(size)})")
        
        return {
            'success': True,
            'filename': filename,
            'filepath': filepath,
            'size': size,
            'size_str': get_file_size_str(size)
        }
        
    except Exception as e:
        logger.error(f"❌ Failed to save file: {e}")
        return {
            'success': False,
            'error': str(e)
        }

def calculate_file_hash(file_path, algorithm='sha256'):
    """
    Calculate hash of file
    
    Args:
        file_path: Path to file
        algorithm: Hash algorithm (md5, sha1, sha256)
        
    Returns:
        str: Hash value or None if error
    """
    try:
        hash_func = hashlib.new(algorithm)
        
        with open(file_path, 'rb') as f:
            for chunk in iter(lambda: f.read(4096), b''):
                hash_func.update(chunk)
        
        return hash_func.hexdigest()
        
    except Exception as e:
        logger.error(f"❌ Failed to calculate hash for {file_path}: {e}")
        return None

def get_folder_size(folder_path):
    """
    Calculate total size of folder
    
    Args:
        folder_path: Path to folder
        
    Returns:
        int: Total size in bytes
    """
    total_size = 0
    
    try:
        for dirpath, dirnames, filenames in os.walk(folder_path):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                total_size += os.path.getsize(filepath)
    except Exception as e:
        logger.error(f"❌ Error calculating folder size: {e}")
    
    return total_size

def copy_file_with_metadata(src_path, dst_path):
    """
    Copy file preserving metadata
    
    Args:
        src_path: Source file path
        dst_path: Destination file path
        
    Returns:
        bool: True if successful
    """
    try:
        shutil.copy2(src_path, dst_path)
        logger.info(f"✅ Copied {src_path} to {dst_path}")
        return True
    except Exception as e:
        logger.error(f"❌ Failed to copy {src_path}: {e}")
        return False

def move_file(src_path, dst_path):
    """
    Move file to new location
    
    Args:
        src_path: Source file path
        dst_path: Destination file path
        
    Returns:
        bool: True if successful
    """
    try:
        shutil.move(src_path, dst_path)
        logger.info(f"✅ Moved {src_path} to {dst_path}")
        return True
    except Exception as e:
        logger.error(f"❌ Failed to move {src_path}: {e}")
        return False

def get_file_extension(filename):
    """
    Get file extension
    
    Args:
        filename: Name of file
        
    Returns:
        str: Extension (with dot) or empty string
    """
    return os.path.splitext(filename)[1].lower()

def get_filename_without_extension(filename):
    """
    Get filename without extension
    
    Args:
        filename: Name of file
        
    Returns:
        str: Filename without extension
    """
    return os.path.splitext(filename)[0]

def list_files(folder_path, pattern=None, recursive=False):
    """
    List files in folder
    
    Args:
        folder_path: Path to folder
        pattern: Optional file pattern (e.g., '*.jpg')
        recursive: Whether to search subfolders
        
    Returns:
        list: List of file paths
    """
    files = []
    
    try:
        if recursive:
            for root, dirs, filenames in os.walk(folder_path):
                for filename in filenames:
                    if pattern and not filename.endswith(pattern):
                        continue
                    files.append(os.path.join(root, filename))
        else:
            for filename in os.listdir(folder_path):
                filepath = os.path.join(folder_path, filename)
                if os.path.isfile(filepath):
                    if pattern and not filename.endswith(pattern):
                        continue
                    files.append(filepath)
    except Exception as e:
        logger.error(f"❌ Error listing files: {e}")
    
    return files

def create_temp_file(content=None, suffix='.tmp'):
    """
    Create temporary file
    
    Args:
        content: Optional content to write
        suffix: File suffix
        
    Returns:
        str: Path to temp file
    """
    import tempfile
    
    fd, path = tempfile.mkstemp(suffix=suffix)
    
    if content:
        with os.fdopen(fd, 'w') as f:
            f.write(content)
    else:
        os.close(fd)
    
    return path