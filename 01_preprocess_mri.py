"""
MRI Preprocessing Pipeline
Input: NIfTI files from converted DICOM
Output: Preprocessed NPZ files ready for training (96x96x96)
"""

import os
import numpy as np
import nibabel as nib
from scipy import ndimage
from scipy.ndimage import binary_erosion
import pandas as pd
from pathlib import Path
import multiprocessing as mp
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class MRIPreprocessor:
    def __init__(self, input_dir, output_dir, target_shape=(96, 96, 96)):
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.target_shape = target_shape
        os.makedirs(output_dir, exist_ok=True)
        
    def skull_strip(self, img_data):
        """Simple skull stripping using threshold + morphological ops"""
        # Otsu-like thresholding (use median intensity as baseline)
        threshold = np.median(img_data[img_data > 0]) * 0.5
        binary_mask = img_data > threshold
        
        # Morphological operations to clean
        binary_mask = ndimage.binary_opening(binary_mask, iterations=1)
        binary_mask = ndimage.binary_closing(binary_mask, iterations=2)
        
        # Keep largest connected component (brain)
        labeled, num_features = ndimage.label(binary_mask)
        if num_features > 0:
            sizes = np.bincount(labeled.ravel())
            largest_label = np.argmax(sizes[1:]) + 1
            brain_mask = labeled == largest_label
        else:
            brain_mask = binary_mask
            
        return img_data * brain_mask, brain_mask
    
    def intensity_normalize(self, img_data, mask):
        """Zero-mean, unit-variance normalization within brain region"""
        brain_voxels = img_data[mask > 0]
        if len(brain_voxels) > 0:
            mean = np.mean(brain_voxels)
            std = np.std(brain_voxels)
            if std > 0:
                img_data = (img_data - mean) / std
        return img_data
    
    def resample_to_target(self, img_data, affine, target_shape):
        """Resample to target shape using linear interpolation"""
        from scipy.ndimage import map_coordinates
        
        # Calculate scaling factors
        current_shape = np.array(img_data.shape)
        target_shape = np.array(target_shape)
        scale = current_shape / target_shape
        
        # Create coordinate grid for target volume
        coords = np.mgrid[0:target_shape[0], 0:target_shape[1], 0:target_shape[2]]
        coords = coords * scale[:, np.newaxis, np.newaxis, np.newaxis]
        
        # Map coordinates (handle out of bounds gracefully)
        resampled = np.zeros(target_shape, dtype=np.float32)
        for i in range(target_shape[0]):
            resampled[i] = map_coordinates(
                img_data, 
                [coords[0, i], coords[1, i], coords[2, i]],
                order=1, 
                mode='constant', 
                cval=0
            )
        
        return resampled.astype(np.float32)
    
    def process_single_file(self, nifti_path, subject_id, label):
        """Process a single NIfTI file"""
        try:
            # Load NIfTI
            img = nib.load(nifti_path)
            img_data = np.array(img.get_fdata(), dtype=np.float32)
            affine = img.affine
            
            # Handle orientation (ensure proper axis order)
            if len(img_data.shape) != 3:
                print(f"⚠️ Skipping {subject_id}: Wrong dimensions {img_data.shape}")
                return None
            
            # Preprocessing steps
            # 1. Skull strip
            img_stripped, brain_mask = self.skull_strip(img_data)
            
            # 2. Intensity normalize
            img_normalized = self.intensity_normalize(img_stripped, brain_mask)
            
            # 3. Resample
            img_resampled = self.resample_to_target(img_normalized, affine, self.target_shape)
            
            # 4. Save as NPZ
            output_path = os.path.join(
                self.output_dir, 
                f"{subject_id}_{label}.npz"
            )
            np.savez_compressed(output_path, mri=img_resampled, label=label)
            
            return output_path
        except Exception as e:
            print(f"❌ Error processing {subject_id}: {str(e)}")
            return None
    
    def process_dataset(self, metadata_csv):
        """Process entire dataset"""
        df = pd.read_csv(metadata_csv)
        
        # Group by subject to get unique (subject, group) pairs
        subjects = df.groupby('Subject').first().reset_index()
        
        print(f"📊 Found {len(subjects)} unique subjects")
        print(f"Class distribution:\n{subjects['Group'].value_counts()}")
        
        processed = []
        failed = []
        
        for idx, row in tqdm(subjects.iterrows(), total=len(subjects), desc="Processing MRIs"):
            subject_id = row['Subject']
            group = row['Group']
            
            # Find corresponding NIfTI file
            nifti_files = list(Path(self.input_dir).glob(f"**/*{subject_id}*.nii*"))
            
            if not nifti_files:
                failed.append(subject_id)
                continue
            
            # Use first found file
            nifti_path = str(nifti_files[0])
            
            result = self.process_single_file(nifti_path, subject_id, group)
            if result:
                processed.append(result)
            else:
                failed.append(subject_id)
        
        print(f"\n✅ Successfully processed: {len(processed)}")
        print(f"❌ Failed: {len(failed)}")
        
        return processed, failed


if __name__ == "__main__":
    # Configuration
    INPUT_DIR = "./preprocessed_nifti"  # Your NIfTI conversion output
    OUTPUT_DIR = "./preprocessed_mri"
    METADATA_CSV = "./MRI_metadata.csv"
    
    # Create preprocessor
    preprocessor = MRIPreprocessor(INPUT_DIR, OUTPUT_DIR, target_shape=(96, 96, 96))
    
    # Run preprocessing
    print("🚀 Starting MRI preprocessing pipeline...")
    processed, failed = preprocessor.process_dataset(METADATA_CSV)
    
    print("\n" + "="*60)
    print("✅ Preprocessing complete!")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Ready for model training.")
    print("="*60)
