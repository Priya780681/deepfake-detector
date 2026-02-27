# training/dataset_prep.py
"""
Dataset Preparation Script
Downloads and prepares datasets for training
"""

import os
import zipfile
import requests
import shutil
from tqdm import tqdm
import random
from sklearn.model_selection import train_test_split

class DatasetPreparator:
    def __init__(self, base_dir='data'):
        self.base_dir = base_dir
        self.train_dir = os.path.join(base_dir, 'train')
        self.val_dir = os.path.join(base_dir, 'validation')
        self.test_dir = os.path.join(base_dir, 'test')
        
        # Create directories
        for dir_path in [self.train_dir, self.val_dir, self.test_dir]:
            os.makedirs(os.path.join(dir_path, 'real'), exist_ok=True)
            os.makedirs(os.path.join(dir_path, 'fake'), exist_ok=True)
    
    def download_dataset(self, url, destination):
        """
        Download dataset from URL with progress bar
        """
        response = requests.get(url, stream=True)
        total_size = int(response.headers.get('content-length', 0))
        
        with open(destination, 'wb') as file:
            with tqdm(total=total_size, unit='B', unit_scale=True, desc=destination) as pbar:
                for data in response.iter_content(chunk_size=1024):
                    file.write(data)
                    pbar.update(len(data))
    
    def extract_zip(self, zip_path, extract_path):
        """
        Extract zip file
        """
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_path)
    
    def prepare_celeba_dataset(self):
        """
        Prepare CelebA dataset (real faces)
        """
        print("📥 Downloading CelebA dataset (real faces)...")
        # CelebA dataset URL (you may need to register)
        # This is a placeholder - actual download may require authentication
        
        # For now, print instructions
        print("""
        To get real face images:
        1. Download CelebA dataset from: https://www.kaggle.com/jessicali9530/celeba-dataset
        2. Extract and place real images in data/train/real/
        3. Place validation images in data/validation/real/
        """)
    
    def prepare_ffhq_dataset(self):
        """
        Prepare FFHQ dataset (high quality real faces)
        """
        print("📥 FFHQ dataset information:")
        print("Download from: https://github.com/NVlabs/ffhq-dataset")
    
    def prepare_deepfake_datasets(self):
        """
        Prepare deepfake datasets
        """
        print("📥 Deepfake datasets:")
        print("""
        Popular deepfake datasets:
        1. FaceForensics++: https://github.com/ondyari/FaceForensics
        2. DFDC (Deepfake Detection Challenge): https://www.kaggle.com/c/deepfake-detection-challenge
        3. Celeb-DF: http://www.cs.albany.edu/~lsw/celeba-df/
        """)
    
    def split_dataset(self, source_dir, train_ratio=0.7, val_ratio=0.15):
        """
        Split dataset into train/val/test
        """
        for category in ['real', 'fake']:
            category_path = os.path.join(source_dir, category)
            if not os.path.exists(category_path):
                continue
            
            # Get all files
            files = os.listdir(category_path)
            files = [f for f in files if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            
            # Split
            train_files, temp_files = train_test_split(files, train_size=train_ratio, random_state=42)
            val_files, test_files = train_test_split(temp_files, test_size=0.5, random_state=42)
            
            # Copy files to respective directories
            for file_list, target_dir in [
                (train_files, self.train_dir),
                (val_files, self.val_dir),
                (test_files, self.test_dir)
            ]:
                target_category = os.path.join(target_dir, category)
                for file in file_list:
                    src = os.path.join(category_path, file)
                    dst = os.path.join(target_category, file)
                    shutil.copy2(src, dst)
            
            print(f"✓ {category}: {len(train_files)} train, {len(val_files)} val, {len(test_files)} test")
    
    def create_sample_dataset(self, num_samples=1000):
        """
        Create a small sample dataset for testing
        """
        print(f"📝 Creating sample dataset with {num_samples} images...")
        
        # This would generate or download sample images
        # For now, create placeholder
        for category in ['real', 'fake']:
            for i in range(num_samples // 2):
                # Create empty file as placeholder
                file_path = os.path.join(self.train_dir, category, f"sample_{i}.jpg")
                open(file_path, 'a').close()
        
        print("✓ Sample dataset created")

if __name__ == "__main__":
    prep = DatasetPreparator()
    
    print("="*50)
    print("DEEPFAKE DATASET PREPARATION")
    print("="*50)
    print("\nOptions:")
    print("1. Download CelebA (real faces)")
    print("2. Download FFHQ (real faces)")
    print("3. Download FaceForensics++ (deepfakes)")
    print("4. Create sample dataset")
    print("5. Split existing dataset")
    
    choice = input("\nEnter choice (1-5): ")
    
    if choice == '1':
        prep.prepare_celeba_dataset()
    elif choice == '2':
        prep.prepare_ffhq_dataset()
    elif choice == '3':
        prep.prepare_deepfake_datasets()
    elif choice == '4':
        num = int(input("Number of samples: "))
        prep.create_sample_dataset(num)
    elif choice == '5':
        source = input("Source directory: ")
        prep.split_dataset(source)