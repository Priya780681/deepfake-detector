# modules/module3_feature_extraction/noise_analyzer.py
"""
Noise Analysis Module
Analyzes noise patterns to detect GAN artifacts
"""

import numpy as np
import cv2
from scipy import stats

def analyze_noise(image):
    """
    Comprehensive noise analysis
    
    Args:
        image: Input image
        
    Returns:
        dict: Noise features
    """
    features = {}
    
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    
    # Convert to float
    if gray.max() > 1.0:
        gray = gray / 255.0
    
    # 1. Estimate noise level
    noise_level = estimate_noise_level(gray)
    features['noise_level'] = noise_level
    
    # 2. Analyze noise distribution
    noise_dist = analyze_noise_distribution(gray)
    features.update(noise_dist)
    
    # 3. Check noise consistency
    noise_consistency = check_noise_consistency(gray)
    features['noise_consistency'] = noise_consistency
    
    # 4. PRNU analysis (Photo Response Non-Uniformity)
    prnu_score = analyze_prnu(gray)
    features['prnu_score'] = prnu_score
    
    # 5. High frequency analysis
    high_freq = analyze_high_frequency(gray)
    features['high_frequency_energy'] = high_freq
    
    # Calculate fake probability based on noise
    fake_prob = calculate_fake_probability(features)
    features['fake_probability_noise'] = fake_prob
    
    return features

def estimate_noise_level(image):
    """
    Estimate noise level using Laplacian operator
    """
    # Apply Laplacian
    lap = cv2.Laplacian(image, cv2.CV_64F)
    
    # Calculate variance (noise level)
    noise_var = np.var(lap)
    
    # Normalize
    noise_level = min(noise_var / 1000, 1.0)
    
    return float(noise_level)

def analyze_noise_distribution(image):
    """
    Analyze the distribution of noise
    """
    # Extract noise
    blurred = cv2.GaussianBlur(image, (5,5), 0)
    noise = image - blurred
    
    # Flatten noise
    noise_flat = noise.flatten()
    
    # Calculate statistics
    mean = np.mean(noise_flat)
    std = np.std(noise_flat)
    skewness = stats.skew(noise_flat)
    kurtosis = stats.kurtosis(noise_flat)
    
    # Real images: Gaussian-like noise
    # Fake images: Non-Gaussian patterns
    
    return {
        'noise_mean': float(mean),
        'noise_std': float(std),
        'noise_skewness': float(skewness),
        'noise_kurtosis': float(kurtosis)
    }

def check_noise_consistency(image):
    """
    Check if noise pattern is consistent across image
    """
    h, w = image.shape
    
    # Divide image into blocks
    block_size = 32
    blocks_h = h // block_size
    blocks_w = w // block_size
    
    noise_levels = []
    
    for i in range(blocks_h):
        for j in range(blocks_w):
            block = image[i*block_size:(i+1)*block_size, 
                         j*block_size:(j+1)*block_size]
            noise_levels.append(estimate_noise_level(block))
    
    # Calculate consistency (low variance = consistent)
    consistency = 1.0 - min(np.std(noise_levels) / np.mean(noise_levels), 1.0)
    
    return float(consistency)

def analyze_prnu(image):
    """
    Photo Response Non-Uniformity analysis
    PRNU is a unique fingerprint of cameras
    GAN images lack PRNU
    """
    # Simplified PRNU estimation
    # Apply high-pass filter
    kernel = np.array([[-1, -1, -1],
                       [-1,  8, -1],
                       [-1, -1, -1]]) / 8
    
    high_pass = cv2.filter2D(image, -1, kernel)
    
    # PRNU strength
    prnu_strength = np.std(high_pass)
    
    return float(prnu_strength)

def analyze_high_frequency(image):
    """
    Analyze high-frequency components
    """
    # Apply FFT
    f = np.fft.fft2(image)
    fshift = np.fft.fftshift(f)
    
    # Create high-pass filter
    rows, cols = image.shape
    crow, ccol = rows//2, cols//2
    
    mask = np.ones((rows, cols), np.uint8)
    r = 30  # Radius to block
    mask[crow-r:crow+r, ccol-r:ccol+r] = 0
    
    # Apply mask
    fshift_high = fshift * mask
    
    # Inverse FFT
    f_ishift = np.fft.ifftshift(fshift_high)
    img_high = np.fft.ifft2(f_ishift)
    img_high = np.abs(img_high)
    
    # Energy in high frequencies
    high_freq_energy = np.mean(img_high)
    
    return float(high_freq_energy)

def calculate_fake_probability(noise_features):
    """
    Calculate probability that image is fake based on noise
    """
    # Heuristic rules
    fake_indicators = 0
    total_indicators = 0
    
    # Too little noise (GANs often have less noise)
    if noise_features.get('noise_level', 0) < 0.1:
        fake_indicators += 1
    total_indicators += 1
    
    # Unusual skewness
    skewness = noise_features.get('noise_skewness', 0)
    if abs(skewness) > 1.0:
        fake_indicators += 1
    total_indicators += 1
    
    # Low PRNU
    if noise_features.get('prnu_score', 0) < 0.05:
        fake_indicators += 1
    total_indicators += 1
    
    # High frequency energy too low or too high
    hf = noise_features.get('high_frequency_energy', 0)
    if hf < 0.01 or hf > 0.5:
        fake_indicators += 1
    total_indicators += 1
    
    # Inconsistent noise
    if noise_features.get('noise_consistency', 1) < 0.5:
        fake_indicators += 1
    total_indicators += 1
    
    return fake_indicators / total_indicators