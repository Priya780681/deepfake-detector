# modules/module3_feature_extraction/artifact_detector.py
"""
Artifact Detection Module
Detects GAN-specific artifacts and inconsistencies
"""

import numpy as np
import cv2
from scipy import signal
from scipy.fftpack import fft2, fftshift

def detect_gan_artifacts(image):
    """
    Detect GAN-specific artifacts
    
    Args:
        image: Input image
        
    Returns:
        dict: Artifact detection results
    """
    artifacts = {}
    
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    
    # 1. Check for checkerboard artifacts
    artifacts['checkerboard_score'] = detect_checkerboard_artifacts(gray)
    
    # 2. Frequency domain analysis
    freq_artifacts = analyze_frequency_domain(gray)
    artifacts.update(freq_artifacts)
    
    # 3. Edge artifacts
    artifacts['edge_artifact_score'] = detect_edge_artifacts(gray)
    
    # 4. Color artifacts
    if len(image.shape) == 3:
        artifacts['color_artifact_score'] = detect_color_artifacts(image)
    
    # 5. Blinking artifacts (for faces)
    artifacts['blinking_artifact'] = detect_blinking_artifacts(image)
    
    # 6. Eye reflection analysis
    artifacts['eye_reflection_score'] = analyze_eye_reflections(image)
    
    # Overall artifact score
    artifact_scores = [v for k, v in artifacts.items() if isinstance(v, (int, float))]
    artifacts['overall_artifact_score'] = float(np.mean(artifact_scores))
    
    return artifacts

def detect_checkerboard_artifacts(image):
    """
    Detect checkerboard patterns common in GAN upscaling
    """
    # Apply Laplacian of Gaussian
    log = cv2.GaussianBlur(image, (3,3), 0)
    log = cv2.Laplacian(log, cv2.CV_64F)
    
    # Look for periodic patterns
    fft = np.fft.fft2(log)
    fft_shift = np.fft.fftshift(fft)
    magnitude = np.abs(fft_shift)
    
    # Check for peaks at certain frequencies
    h, w = magnitude.shape
    center_h, center_w = h//2, w//2
    
    # Look for peaks at checkerboard frequencies
    peak_freq = 0
    for i in range(-2, 3):
        for j in range(-2, 3):
            if i == 0 and j == 0:
                continue
            y = center_h + i * (h//8)
            x = center_w + j * (w//8)
            if 0 <= y < h and 0 <= x < w:
                peak_freq += magnitude[y, x]
    
    # Normalize
    checkerboard_score = min(peak_freq / (h*w), 1.0)
    
    return float(checkerboard_score)

def analyze_frequency_domain(image):
    """
    Analyze frequency domain for GAN fingerprints
    """
    # Apply FFT
    f = np.fft.fft2(image)
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift)
    
    # Normalize
    magnitude = magnitude / magnitude.max()
    
    # Calculate frequency statistics
    h, w = magnitude.shape
    center_h, center_w = h//2, w//2
    
    # Low frequency energy (center)
    low_radius = min(h, w) // 8
    low_mask = create_circular_mask(h, w, center_h, center_w, low_radius)
    low_energy = np.mean(magnitude[low_mask])
    
    # High frequency energy (outside center)
    high_mask = ~low_mask
    high_energy = np.mean(magnitude[high_mask])
    
    # Mid frequency
    mid_radius = min(h, w) // 4
    mid_mask = create_circular_mask(h, w, center_h, center_w, mid_radius)
    mid_energy = np.mean(magnitude[mid_mask & ~low_mask])
    
    # GANs often have unusual frequency distribution
    freq_ratio = high_energy / (low_energy + 1e-6)
    
    # Check for grid patterns
    grid_score = detect_grid_patterns(magnitude)
    
    return {
        'low_freq_energy': float(low_energy),
        'mid_freq_energy': float(mid_energy),
        'high_freq_energy': float(high_energy),
        'freq_ratio': float(freq_ratio),
        'grid_pattern_score': grid_score
    }

def create_circular_mask(h, w, center_h, center_w, radius):
    """
    Create circular mask for frequency filtering
    """
    Y, X = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((X - center_w)**2 + (Y - center_h)**2)
    mask = dist_from_center <= radius
    return mask

def detect_grid_patterns(magnitude):
    """
    Detect grid patterns in frequency domain
    """
    h, w = magnitude.shape
    
    # Look for peaks along axes
    center_h, center_w = h//2, w//2
    
    # Horizontal line
    horizontal_line = magnitude[center_h, :]
    # Vertical line
    vertical_line = magnitude[:, center_w]
    
    # Find peaks
    horizontal_peaks = len(signal.find_peaks(horizontal_line)[0])
    vertical_peaks = len(signal.find_peaks(vertical_line)[0])
    
    # Normalize
    grid_score = (horizontal_peaks + vertical_peaks) / (h + w) * 10
    
    return float(min(grid_score, 1.0))

def detect_edge_artifacts(image):
    """
    Detect artifacts around edges
    """
    # Detect edges
    edges = cv2.Canny(image, 50, 150)
    
    # Dilate edges
    kernel = np.ones((5,5), np.uint8)
    dilated = cv2.dilate(edges, kernel, iterations=1)
    
    # Look at regions around edges
    edge_region = cv2.bitwise_and(image, image, mask=dilated)
    
    # Analyze edge region texture
    if np.sum(dilated) > 0:
        # Calculate local variance in edge regions
        local_var = cv2.Laplacian(edge_region, cv2.CV_64F).var()
        
        # Unnatural edges have low variance
        edge_quality = min(local_var / 1000, 1.0)
    else:
        edge_quality = 0.5
    
    return float(1.0 - edge_quality)  # Higher = more artifacts

def detect_color_artifacts(image):
    """
    Detect color artifacts (color bleeding, unnatural colors)
    """
    # Convert to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    
    # Split channels
    l, a, b = cv2.split(lab)
    
    # Check color distribution
    a_std = np.std(a)
    b_std = np.std(b)
    
    # Unnatural color patterns
    color_artifact = min((a_std + b_std) / 256, 1.0)
    
    # Check color bleeding at edges
    edges = cv2.Canny(l, 50, 150)
    dilated = cv2.dilate(edges, np.ones((3,3), np.uint8), iterations=1)
    
    # Color difference across edges
    if np.sum(dilated) > 0:
        edge_pixels_a = a[dilated > 0]
        edge_pixels_b = b[dilated > 0]
        
        if len(edge_pixels_a) > 0:
            edge_color_var = np.std(edge_pixels_a) + np.std(edge_pixels_b)
            color_bleeding = min(edge_color_var / 100, 1.0)
        else:
            color_bleeding = 0
    else:
        color_bleeding = 0
    
    return float((color_artifact + color_bleeding) / 2)

def detect_blinking_artifacts(image):
    """
    Detect unnatural eye blinking patterns (for faces)
    """
    # This is simplified - real implementation would need multiple frames
    # For single image, check if eyes look unnatural
    
    # Try to detect eyes
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_eye.xml'
    )
    
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    eyes = eye_cascade.detectMultiScale(gray, 1.1, 4)
    
    if len(eyes) < 2:
        return 0.5  # Not enough eyes to judge
    
    # Check eye region texture
    eye_regions = []
    for (ex, ey, ew, eh) in eyes[:2]:
        eye_region = gray[ey:ey+eh, ex:ex+ew]
        eye_regions.append(eye_region)
    
    # Calculate texture in eye regions
    eye_textures = [np.std(region) for region in eye_regions]
    
    # Unnatural if too smooth
    blinking_artifact = 1.0 - min(np.mean(eye_textures) / 50, 1.0)
    
    return float(blinking_artifact)

def analyze_eye_reflections(image):
    """
    Analyze reflections in eyes
    """
    # Try to detect eyes
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_eye.xml'
    )
    
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    eyes = eye_cascade.detectMultiScale(gray, 1.1, 4)
    
    if len(eyes) < 2:
        return 0.5
    
    reflection_scores = []
    
    for (ex, ey, ew, eh) in eyes[:2]:
        eye_region = gray[ey:ey+eh, ex:ex+ew]
        
        # Look for bright spots (reflections)
        _, max_val, _, max_loc = cv2.minMaxLoc(eye_region)
        
        # Check if reflection is natural (circular, not too bright)
        reflection_score = max_val / 255.0
        
        # Check reflection shape
        _, threshold = cv2.threshold(eye_region, max_val - 30, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Check circularity
            for contour in contours:
                area = cv2.contourArea(contour)
                perimeter = cv2.arcLength(contour, True)
                if perimeter > 0:
                    circularity = 4 * np.pi * area / (perimeter * perimeter)
                    if circularity > 0.7:  # Circular reflection
                        reflection_scores.append(0.2)  # Natural
                    else:
                        reflection_scores.append(0.8)  # Unnatural
        else:
            reflection_scores.append(0.9)  # No reflection (suspicious)
    
    return float(np.mean(reflection_scores)) if reflection_scores else 0.5