# run.py
"""
Entry point for Deepfake Detection System
Run this file to start the application
"""

import os
import sys
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/app.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def check_dependencies():
    """Check if all required dependencies are installed"""
    try:
        import flask
        import tensorflow
        import cv2
        import numpy
        logger.info("✅ All core dependencies found")
        return True
    except ImportError as e:
        logger.error(f"❌ Missing dependency: {e}")
        logger.info("Please run: pip install -r requirements.txt")
        return False

def check_folders():
    """Create required folders if they don't exist"""
    folders = [
        'static/uploads',
        'logs',
        'modules/module4_detection_model/models'
    ]
    
    for folder in folders:
        os.makedirs(folder, exist_ok=True)
        logger.info(f"✅ Folder ensured: {folder}")

def print_banner():
    """Print welcome banner"""
    banner = """
    ╔══════════════════════════════════════════════════════════╗
    ║                                                          ║
    ║   ██████╗ ███████╗███████╗██████╗  ██████╗  █████╗      ║
    ║   ██╔══██╗██╔════╝██╔════╝██╔══██╗██╔════╝ ██╔══██╗     ║
    ║   ██║  ██║█████╗  █████╗  ██████╔╝██║  ███╗███████║     ║
    ║   ██║  ██║██╔══╝  ██╔══╝  ██╔═══╝ ██║   ██║██╔══██║     ║
    ║   ██████╔╝███████╗███████╗██║     ╚██████╔╝██║  ██║     ║
    ║   ╚═════╝ ╚══════╝╚══════╝╚═╝      ╚═════╝ ╚═╝  ╚═╝     ║
    ║                                                          ║
    ║           DEEPFAKE DETECTION SYSTEM v1.0                ║
    ║                                                          ║
    ╠══════════════════════════════════════════════════════════╣
    ║                                                          ║
    ║   🚀 Starting application...                             ║
    ║   📂 Upload folder: static/uploads                       ║
    ║   🧠 Default model: ensemble                             ║
    ║   🎯 Confidence threshold: 0.5                           ║
    ║                                                          ║
    ║   🌐 Access the application at:                          ║
    ║   🔗 http://localhost:5000                               ║
    ║                                                          ║
    ╚══════════════════════════════════════════════════════════╝
    """
    print(banner)

def main():
    """Main entry point"""
    print_banner()
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Create required folders
    check_folders()
    
    # Import app here to avoid circular imports
    from app import app
    
    # Log startup
    logger.info("="*50)
    logger.info("🚀 Deepfake Detection System starting...")
    logger.info(f"📅 Startup time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"📂 Upload folder: static/uploads")
    logger.info(f"🧠 Default model: ensemble")
    logger.info("="*50)
    
    # Run app
    try:
        app.run(
            host='0.0.0.0',
            port=5000,
            debug=True,
            threaded=True
        )
    except KeyboardInterrupt:
        logger.info("👋 Shutting down gracefully...")
    except Exception as e:
        logger.error(f"❌ Fatal error: {e}")
        sys.exit(1)

if __name__ == '__main__':
    main()