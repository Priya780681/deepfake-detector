# modules/module3_feature_extraction/texture_analyzer.py
"""
Texture Analysis Module
Analyzes image textures using LBP and other methods
"""

import numpy as np
import cv2
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops

def analyze_texture(image):
    """
    Comprehensive texture analysis
    
    Args:
        image: Input image (RGB or grayscale)
        
    Returns:
        dict: Texture features
    """
    features = {}
    
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        if image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image[:,:,0]
    else:
        gray = image
    
    # Convert to uint8 if needed
    if gray.max() <= 1.0:
        gray = (gray * 255).astype('uint8')
    
    # 1. LBP Features
    lbp_features = extract_lbp_features(gray)
    features.update(lbp_features)
    
    # 2. Haralick Texture Features
    haralick_features = extract_haralick_features(gray)
    features.update(haralick_features)
    
    # 3. Gabor Filter Features
    gabor_features = extract_gabor_features(gray)
    features.update(gabor_features)
    
    # 4. Edge Density
    edges = cv2.Canny(gray, 50, 150)
    features['edge_density'] = float(np.sum(edges > 0) / edges.size)
    
    # 5. Texture Complexity
    features['texture_complexity'] = float(calculate_texture_complexity(gray))
    
    return features

def extract_lbp_features(image, radius=1, n_points=8):
    """
    Extract Local Binary Pattern features
    """
    # Calculate LBP
    lbp = local_binary_pattern(image, n_points, radius, method='uniform')
    
    # Calculate histogram
    n_bins = int(lbp.max() + 1)
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
    
    # Normalize histogram
    hist = hist.astype('float32')
    hist /= (hist.sum() + 1e-6)
    
    # Calculate statistics
    features = {
        'lbp_histogram': hist.tolist(),
        'lbp_entropy': float(-np.sum(hist * np.log2(hist + 1e-10))),
        'lbp_uniformity': float(np.sum(hist**2))
    }
    
    return features

def extract_haralick_features(image):
    """
    Extract Haralick texture features using GLCM
    """
    # Calculate GLCM
    glcm = graycomatrix(image, [1], [0, np.pi/4, np.pi/2, 3*np.pi/4], 256, symmetric=True)
    
    features = {}
    
    # Calculate properties for each angle
    for angle_idx, angle in enumerate([0, 45, 90, 135]):
        glcm_angle = glcm[:, :, 0, angle_idx]
        
        features[f'contrast_{angle}'] = float(graycoprops(glcm, 'contrast')[0, angle_idx])
        features[f'dissimilarity_{angle}'] = float(graycoprops(glcm, 'dissimilarity')[0, angle_idx])
        features[f'homogeneity_{angle}'] = float(graycoprops(glcm, 'homogeneity')[0, angle_idx])
        features[f'energy_{angle}'] = float(graycoprops(glcm, 'energy')[0, angle_idx])
        features[f'correlation_{angle}'] = float(graycoprops(glcm, 'correlation')[0, angle_idx])
        features[f'ASM_{angle}'] = float(graycoprops(glcm, 'ASM')[0, angle_idx])
    
    return features

def extract_gabor_features(image):
    """
    Extract Gabor filter features
    """
    features = {}
    
    # Define Gabor filter parameters
    frequencies = [0.1, 0.3, 0.5]
    angles = [0, 45, 90, 135]
    
    gabor_responses = []
    
    for freq in frequencies:
        for angle in angles:
            # Create Gabor kernel
            kernel = cv2.getGaborKernel(
                (21, 21), 5, np.radians(angle), 1/freq, 0.5, 0, ktype=cv2.CV_32F
            )
            
            # Apply filter
            filtered = cv2.filter2D(image, cv2.CV_8UC3, kernel)
            gabor_responses.append(filtered)
            
            # Calculate statistics
            features[f'gabor_mean_f{freq}_a{angle}'] = float(np.mean(filtered))
            features[f'gabor_std_f{freq}_a{angle}'] = float(np.std(filtered))
    
    return features

def calculate_texture_complexity(image):
    """
    Calculate texture complexity score
    """
    # Local variance
    local_var = cv2.Laplacian(image, cv2.CV_64F).var()
    
    # Number of unique pixel values
    unique_pixels = len(np.unique(image))
    
    # Combine metrics
    complexity = (local_var / 1000) * (unique_pixels / 256)
    
    return min(complexity, 10.0)  # Cap at 10