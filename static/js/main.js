// ========================================
// DEEPFAKE DETECTOR - MAIN JAVASCRIPT
// ========================================

// DOM Elements
document.addEventListener('DOMContentLoaded', function() {
    // Initialize all components
    initUploadArea();
    initTooltips();
    initModals();
    initToastNotifications();
    initFormValidation();
    initThemeToggle();
    initMobileMenu();
});

// ========================================
// UPLOAD AREA HANDLING
// ========================================
function initUploadArea() {
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    const previewArea = document.getElementById('previewArea');
    const loadingSpinner = document.getElementById('loadingSpinner');
    const uploadForm = document.getElementById('uploadForm');
    
    if (!dropZone || !fileInput) return;
    
    // Drag & Drop Events
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });
    
    dropZone.addEventListener('dragleave', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
    });
    
    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        
        if (e.dataTransfer.files.length > 0) {
            handleFileUpload(e.dataTransfer.files[0]);
        }
    });
    
    dropZone.addEventListener('click', () => {
        fileInput.click();
    });
    
    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFileUpload(e.target.files[0]);
        }
    });
    
    // Remove button
    const removeBtn = document.getElementById('removeBtn');
    if (removeBtn) {
        removeBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            resetUpload();
        });
    }
    
    // Change button
    const changeBtn = document.getElementById('changeBtn');
    if (changeBtn) {
        changeBtn.addEventListener('click', () => {
            fileInput.click();
        });
    }
    
    // Form submit
    if (uploadForm) {
        uploadForm.addEventListener('submit', (e) => {
            e.preventDefault();
            
            if (!fileInput.files[0]) {
                showToast('Please select an image first!', 'error');
                return;
            }
            
            // Show loading
            if (previewArea) previewArea.style.display = 'none';
            if (loadingSpinner) loadingSpinner.style.display = 'block';
            
            // Submit form
            const formData = new FormData();
            formData.append('file', fileInput.files[0]);
            
            fetch('/upload', {
                method: 'POST',
                body: formData
            })
            .then(response => response.text())
            .then(html => {
                document.open();
                document.write(html);
                document.close();
            })
            .catch(error => {
                console.error('Error:', error);
                showToast('Upload failed. Please try again.', 'error');
                if (loadingSpinner) loadingSpinner.style.display = 'none';
                if (previewArea) previewArea.style.display = 'block';
            });
        });
    }
}

// Handle File Upload
function handleFileUpload(file) {
    const MAX_FILE_SIZE = 16 * 1024 * 1024; // 16MB
    const ALLOWED_TYPES = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp'];
    
    // Validate file type
    if (!ALLOWED_TYPES.includes(file.type)) {
        showToast('Invalid file type. Please upload JPG, PNG, or WEBP images only.', 'error');
        return;
    }
    
    // Validate file size
    if (file.size > MAX_FILE_SIZE) {
        showToast(`File too large! Maximum size is ${MAX_FILE_SIZE/(1024*1024)}MB`, 'error');
        return;
    }
    
    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        updatePreview(e.target.result, file);
    };
    reader.readAsDataURL(file);
}

// Update Preview
function updatePreview(imageData, file) {
    const previewImage = document.getElementById('previewImage');
    const fileName = document.getElementById('fileName');
    const fileSize = document.getElementById('fileSize');
    const fileDimensions = document.getElementById('fileDimensions');
    const dropZone = document.getElementById('dropZone');
    const previewArea = document.getElementById('previewArea');
    const uploadBtnContainer = document.getElementById('uploadBtnContainer');
    
    if (previewImage) previewImage.src = imageData;
    
    // Get image dimensions
    const img = new Image();
    img.onload = () => {
        if (fileDimensions) {
            fileDimensions.innerHTML = `<i class="fas fa-expand"></i> ${img.width} x ${img.height}`;
        }
        
        if (img.width < 224 || img.height < 224) {
            showToast('Warning: Image is too small! Minimum size is 224x224 pixels.', 'warning');
        }
    };
    img.src = imageData;
    
    // Set file details
    if (fileName) fileName.innerHTML = `<i class="fas fa-file-image"></i> ${file.name}`;
    if (fileSize) fileSize.innerHTML = `<i class="fas fa-weight"></i> ${formatFileSize(file.size)}`;
    
    // Show preview, hide drop zone
    if (dropZone) dropZone.style.display = 'none';
    if (previewArea) previewArea.style.display = 'block';
    if (uploadBtnContainer) uploadBtnContainer.style.display = 'none';
    
    showToast('Image loaded successfully!', 'success');
}

// Reset Upload
function resetUpload() {
    const fileInput = document.getElementById('fileInput');
    const dropZone = document.getElementById('dropZone');
    const previewArea = document.getElementById('previewArea');
    const uploadBtnContainer = document.getElementById('uploadBtnContainer');
    const loadingSpinner = document.getElementById('loadingSpinner');
    
    if (fileInput) fileInput.value = '';
    if (dropZone) dropZone.style.display = 'block';
    if (previewArea) previewArea.style.display = 'none';
    if (uploadBtnContainer) uploadBtnContainer.style.display = 'none';
    if (loadingSpinner) loadingSpinner.style.display = 'none';
}

// Format File Size
function formatFileSize(bytes) {
    if (bytes < 1024) return bytes + ' B';
    if (bytes < 1024*1024) return (bytes/1024).toFixed(1) + ' KB';
    return (bytes/(1024*1024)).toFixed(1) + ' MB';
}

// ========================================
// TOOLTIP INITIALIZATION
// ========================================
function initTooltips() {
    const tooltips = document.querySelectorAll('[data-tooltip]');
    
    tooltips.forEach(element => {
        const tooltipText = element.getAttribute('data-tooltip');
        
        const tooltip = document.createElement('span');
        tooltip.className = 'tooltip-text';
        tooltip.textContent = tooltipText;
        
        element.classList.add('tooltip');
        element.appendChild(tooltip);
    });
}

// ========================================
// MODAL HANDLING
// ========================================
function initModals() {
    // Open modal buttons
    document.querySelectorAll('[data-modal]').forEach(button => {
        button.addEventListener('click', () => {
            const modalId = button.getAttribute('data-modal');
            openModal(modalId);
        });
    });
    
    // Close modal buttons
    document.querySelectorAll('.modal-close, [data-modal-close]').forEach(button => {
        button.addEventListener('click', () => {
            const modal = button.closest('.modal');
            if (modal) closeModal(modal.id);
        });
    });
    
    // Close on outside click
    document.querySelectorAll('.modal').forEach(modal => {
        modal.addEventListener('click', (e) => {
            if (e.target === modal) {
                closeModal(modal.id);
            }
        });
    });
    
    // Close on ESC key
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape') {
            document.querySelectorAll('.modal.show').forEach(modal => {
                closeModal(modal.id);
            });
        }
    });
}

function openModal(modalId) {
    const modal = document.getElementById(modalId);
    if (!modal) return;
    
    modal.classList.add('show');
    document.body.style.overflow = 'hidden';
}

function closeModal(modalId) {
    const modal = document.getElementById(modalId);
    if (!modal) return;
    
    modal.classList.remove('show');
    document.body.style.overflow = '';
}

// ========================================
// TOAST NOTIFICATIONS
// ========================================
function initToastNotifications() {
    // Create toast container if it doesn't exist
    if (!document.querySelector('.toast-container')) {
        const container = document.createElement('div');
        container.className = 'toast-container';
        document.body.appendChild(container);
    }
}

function showToast(message, type = 'info', title = '') {
    const container = document.querySelector('.toast-container');
    if (!container) return;
    
    // Create toast element
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    
    // Set icon based on type
    let icon = 'info-circle';
    if (type === 'success') icon = 'check-circle';
    if (type === 'error') icon = 'exclamation-circle';
    if (type === 'warning') icon = 'exclamation-triangle';
    
    // Set title based on type if not provided
    if (!title) {
        title = type.charAt(0).toUpperCase() + type.slice(1);
    }
    
    toast.innerHTML = `
        <div class="toast-icon">
            <i class="fas fa-${icon}"></i>
        </div>
        <div class="toast-content">
            <div class="toast-title">${title}</div>
            <div class="toast-message">${message}</div>
        </div>
        <div class="toast-close" onclick="this.parentElement.remove()">
            <i class="fas fa-times"></i>
        </div>
    `;
    
    container.appendChild(toast);
    
    // Auto remove after 5 seconds
    setTimeout(() => {
        toast.style.animation = 'slideOutRight 0.3s ease-out';
        setTimeout(() => toast.remove(), 300);
    }, 5000);
}

// ========================================
// FORM VALIDATION
// ========================================
function initFormValidation() {
    document.querySelectorAll('form[data-validate]').forEach(form => {
        form.addEventListener('submit', validateForm);
    });
    
    document.querySelectorAll('input[required], select[required], textarea[required]').forEach(field => {
        field.addEventListener('blur', validateField);
        field.addEventListener('input', () => clearFieldError(field));
    });
}

function validateForm(e) {
    let isValid = true;
    const form = e.target;
    
    form.querySelectorAll('input[required], select[required], textarea[required]').forEach(field => {
        if (!validateField({ target: field })) {
            isValid = false;
        }
    });
    
    if (!isValid) {
        e.preventDefault();
        showToast('Please fill in all required fields correctly.', 'error');
    }
}

function validateField(e) {
    const field = e.target;
    clearFieldError(field);
    
    if (!field.value.trim()) {
        showFieldError(field, 'This field is required');
        return false;
    }
    
    // Email validation
    if (field.type === 'email' && field.value) {
        const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
        if (!emailRegex.test(field.value)) {
            showFieldError(field, 'Please enter a valid email address');
            return false;
        }
    }
    
    // Min length validation
    if (field.hasAttribute('minlength') && field.value.length < field.getAttribute('minlength')) {
        showFieldError(field, `Minimum length is ${field.getAttribute('minlength')} characters`);
        return false;
    }
    
    // Pattern validation
    if (field.hasAttribute('pattern')) {
        const pattern = new RegExp(field.getAttribute('pattern'));
        if (!pattern.test(field.value)) {
            showFieldError(field, field.getAttribute('data-pattern-message') || 'Invalid format');
            return false;
        }
    }
    
    return true;
}

function showFieldError(field, message) {
    field.classList.add('is-invalid');
    
    let errorDiv = field.nextElementSibling;
    if (!errorDiv || !errorDiv.classList.contains('form-error')) {
        errorDiv = document.createElement('div');
        errorDiv.className = 'form-error';
        field.parentNode.insertBefore(errorDiv, field.nextSibling);
    }
    errorDiv.textContent = message;
}

function clearFieldError(field) {
    field.classList.remove('is-invalid');
    const errorDiv = field.nextElementSibling;
    if (errorDiv && errorDiv.classList.contains('form-error')) {
        errorDiv.remove();
    }
}

// ========================================
// THEME TOGGLE (Light/Dark)
// ========================================
function initThemeToggle() {
    const themeToggle = document.getElementById('themeToggle');
    if (!themeToggle) return;
    
    // Check for saved theme
    const savedTheme = localStorage.getItem('theme');
    if (savedTheme) {
        document.documentElement.setAttribute('data-theme', savedTheme);
    }
    
    themeToggle.addEventListener('click', () => {
        const currentTheme = document.documentElement.getAttribute('data-theme');
        const newTheme = currentTheme === 'dark' ? 'light' : 'dark';
        
        document.documentElement.setAttribute('data-theme', newTheme);
        localStorage.setItem('theme', newTheme);
        
        // Update icon
        const icon = themeToggle.querySelector('i');
        if (icon) {
            icon.className = newTheme === 'dark' ? 'fas fa-sun' : 'fas fa-moon';
        }
    });
}

// ========================================
// MOBILE MENU
// ========================================
function initMobileMenu() {
    const menuToggle = document.getElementById('menuToggle');
    const navLinks = document.querySelector('.nav-links');
    
    if (!menuToggle || !navLinks) return;
    
    menuToggle.addEventListener('click', () => {
        navLinks.classList.toggle('show');
        menuToggle.classList.toggle('active');
    });
    
    // Close menu on link click
    navLinks.querySelectorAll('a').forEach(link => {
        link.addEventListener('click', () => {
            navLinks.classList.remove('show');
            menuToggle.classList.remove('active');
        });
    });
}

// ========================================
// RESULT PAGE FUNCTIONS
// ========================================
function downloadReport() {
    showToast('Preparing report...', 'info');
    
    // Get result data from page
    const result = document.querySelector('.result-verdict')?.textContent || 'UNKNOWN';
    const confidence = document.querySelector('.confidence-value')?.textContent || '0%';
    const imageSrc = document.querySelector('.analyzed-image')?.src || '';
    
    // Create report content
    const reportContent = `
        DEEPFAKE DETECTION REPORT
        =========================
        
        Date: ${new Date().toLocaleString()}
        Result: ${result}
        Confidence: ${confidence}
        
        ANALYSIS DETAILS
        ================
        ${getAnalysisDetails()}
        
        Generated by DeepGuard AI
        ${window.location.href}
    `;
    
    // Create blob and download
    const blob = new Blob([reportContent], { type: 'text/plain' });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `deepfake_report_${Date.now()}.txt`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.URL.revokeObjectURL(url);
    
    showToast('Report downloaded successfully!', 'success');
}

function getAnalysisDetails() {
    const bulletPoints = document.querySelectorAll('.bullet-points li');
    let details = '';
    
    bulletPoints.forEach(point => {
        details += `- ${point.textContent.trim()}\n`;
    });
    
    return details || 'No detailed analysis available';
}

function shareResult(platform) {
    const url = encodeURIComponent(window.location.href);
    const text = encodeURIComponent(`Deepfake Detection Result: ${document.querySelector('.result-verdict')?.textContent} with ${document.querySelector('.confidence-value')?.textContent} confidence`);
    
    let shareUrl;
    switch(platform) {
        case 'whatsapp':
            shareUrl = `https://wa.me/?text=${text}%20${url}`;
            break;
        case 'twitter':
            shareUrl = `https://twitter.com/intent/tweet?text=${text}&url=${url}`;
            break;
        case 'facebook':
            shareUrl = `https://www.facebook.com/sharer/sharer.php?u=${url}`;
            break;
        case 'linkedin':
            shareUrl = `https://www.linkedin.com/sharing/share-offsite/?url=${url}`;
            break;
    }
    
    window.open(shareUrl, '_blank', 'width=600,height=400');
}

function copyShareLink() {
    const shareUrl = window.location.href;
    
    navigator.clipboard.writeText(shareUrl).then(() => {
        showToast('Link copied to clipboard!', 'success');
    }).catch(() => {
        showToast('Failed to copy link', 'error');
    });
}

// ========================================
// ANIMATIONS
// ========================================
function initScrollAnimations() {
    const animatedElements = document.querySelectorAll('[data-animate]');
    
    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                const animation = entry.target.getAttribute('data-animate');
                entry.target.classList.add(animation);
                observer.unobserve(entry.target);
            }
        });
    }, { threshold: 0.1 });
    
    animatedElements.forEach(el => observer.observe(el));
}

// ========================================
// COUNTER ANIMATION
// ========================================
function initCounters() {
    document.querySelectorAll('[data-counter]').forEach(counter => {
        const target = parseInt(counter.getAttribute('data-counter'));
        const duration = parseInt(counter.getAttribute('data-duration')) || 2000;
        const startTime = Date.now();
        
        const updateCounter = () => {
            const elapsed = Date.now() - startTime;
            const progress = Math.min(elapsed / duration, 1);
            
            const current = Math.floor(progress * target);
            counter.textContent = current.toLocaleString();
            
            if (progress < 1) {
                requestAnimationFrame(updateCounter);
            } else {
                counter.textContent = target.toLocaleString();
            }
        };
        
        // Start animation when counter is visible
        const observer = new IntersectionObserver((entries) => {
            if (entries[0].isIntersecting) {
                requestAnimationFrame(updateCounter);
                observer.unobserve(counter);
            }
        });
        
        observer.observe(counter);
    });
}

// ========================================
// IMAGE GALLERY
// ========================================
function initImageGallery() {
    const gallery = document.querySelector('.image-gallery');
    if (!gallery) return;
    
    const lightbox = document.createElement('div');
    lightbox.className = 'lightbox';
    lightbox.innerHTML = `
        <div class="lightbox-content">
            <img src="" alt="" class="lightbox-image">
            <button class="lightbox-close">&times;</button>
            <button class="lightbox-prev"><i class="fas fa-chevron-left"></i></button>
            <button class="lightbox-next"><i class="fas fa-chevron-right"></i></button>
        </div>
    `;
    document.body.appendChild(lightbox);
    
    let currentIndex = 0;
    const images = Array.from(gallery.querySelectorAll('img'));
    
    images.forEach((img, index) => {
        img.addEventListener('click', () => {
            currentIndex = index;
            showLightbox(img.src);
        });
    });
    
    function showLightbox(src) {
        const lightboxImg = lightbox.querySelector('.lightbox-image');
        lightboxImg.src = src;
        lightbox.classList.add('show');
        document.body.style.overflow = 'hidden';
    }
    
    lightbox.querySelector('.lightbox-close').addEventListener('click', () => {
        lightbox.classList.remove('show');
        document.body.style.overflow = '';
    });
    
    lightbox.querySelector('.lightbox-prev').addEventListener('click', () => {
        currentIndex = (currentIndex - 1 + images.length) % images.length;
        lightbox.querySelector('.lightbox-image').src = images[currentIndex].src;
    });
    
    lightbox.querySelector('.lightbox-next').addEventListener('click', () => {
        currentIndex = (currentIndex + 1) % images.length;
        lightbox.querySelector('.lightbox-image').src = images[currentIndex].src;
    });
    
    // Keyboard navigation
    document.addEventListener('keydown', (e) => {
        if (!lightbox.classList.contains('show')) return;
        
        if (e.key === 'Escape') {
            lightbox.classList.remove('show');
            document.body.style.overflow = '';
        } else if (e.key === 'ArrowLeft') {
            lightbox.querySelector('.lightbox-prev').click();
        } else if (e.key === 'ArrowRight') {
            lightbox.querySelector('.lightbox-next').click();
        }
    });
}

// ========================================
// LAZY LOADING IMAGES
// ========================================
function initLazyLoading() {
    const lazyImages = document.querySelectorAll('img[data-src]');
    
    const imageObserver = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                const img = entry.target;
                img.src = img.dataset.src;
                img.classList.add('loaded');
                imageObserver.unobserve(img);
            }
        });
    });
    
    lazyImages.forEach(img => imageObserver.observe(img));
}

// ========================================
// PROGRESS BAR
// ========================================
function updateProgressBar(element, percentage) {
    const fill = element.querySelector('.progress-bar');
    if (!fill) return;
    
    fill.style.width = `${percentage}%`;
    
    // Update text if exists
    const text = element.querySelector('.progress-text');
    if (text) {
        text.textContent = `${Math.round(percentage)}%`;
    }
}

// ========================================
// SEARCH FUNCTIONALITY
// ========================================
function initSearch() {
    const searchInput = document.getElementById('searchInput');
    if (!searchInput) return;
    
    searchInput.addEventListener('input', debounce((e) => {
        const searchTerm = e.target.value.toLowerCase();
        
        document.querySelectorAll('[data-search]').forEach(item => {
            const text = item.textContent.toLowerCase();
            const matches = text.includes(searchTerm);
            
            item.style.display = matches ? '' : 'none';
        });
    }, 300));
}

// Debounce function
function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

// ========================================
// INITIALIZE ALL
// ========================================
document.addEventListener('DOMContentLoaded', function() {
    initTooltips();
    initModals();
    initToastNotifications();
    initFormValidation();
    initThemeToggle();
    initMobileMenu();
    initScrollAnimations();
    initCounters();
    initImageGallery();
    initLazyLoading();
    initSearch();
    
    // Add smooth scrolling to all links
    document.querySelectorAll('a[href^="#"]').forEach(anchor => {
        anchor.addEventListener('click', function (e) {
            e.preventDefault();
            const target = document.querySelector(this.getAttribute('href'));
            if (target) {
                target.scrollIntoView({ behavior: 'smooth' });
            }
        });
    });
});

// Export functions for global use
window.showToast = showToast;
window.openModal = openModal;
window.closeModal = closeModal;
window.downloadReport = downloadReport;
window.shareResult = shareResult;
window.copyShareLink = copyShareLink;