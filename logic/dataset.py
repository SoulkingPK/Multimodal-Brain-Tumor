import os
import glob
import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F

class BraTS2020Dataset(Dataset):
    def __init__(self, data_dir, transform=None):
        """
        data_dir: e.g., 'd:/braintumor_segmentaion_using_difusion_model/data/BraTS2020_TrainingData'
        """
        super().__init__()
        self.data_dir = data_dir
        self.patient_folders = sorted([
            os.path.join(data_dir, d) for d in os.listdir(data_dir) 
            if os.path.isdir(os.path.join(data_dir, d)) and d.startswith("BraTS20_Training")
        ])
        self.transform = transform
        self.target_size = (128, 128, 128)

    def __len__(self):
        return len(self.patient_folders)

    def __getitem__(self, idx):
        patient_path = self.patient_folders[idx]
        patient_id = os.path.basename(patient_path)
        
        # Resolve extensions dynamically
        def get_path(suffix):
            gz_path = os.path.join(patient_path, f"{patient_id}_{suffix}.nii.gz")
            if os.path.exists(gz_path): return gz_path
            return os.path.join(patient_path, f"{patient_id}_{suffix}.nii")
            
        t1_path = get_path("t1")
        t1ce_path = get_path("t1ce")
        t2_path = get_path("t2")
        flair_path = get_path("flair")
        seg_path = get_path("seg")
        
        # We need a robust loading fallback if any file is missing, but typically BraTS has all 4.
        t1 = self.load_nifti(t1_path)
        t1ce = self.load_nifti(t1ce_path)
        t2 = self.load_nifti(t2_path)
        flair = self.load_nifti(flair_path)
        seg = self.load_nifti(seg_path, is_mask=True)
        
        # Normalize MRI modalities
        t1 = self.normalize(t1)
        t1ce = self.normalize(t1ce)
        t2 = self.normalize(t2)
        flair = self.normalize(flair)
        
        # Convert labels: 0,1,2,4 -> 0,1,2,3
        seg[seg == 4] = 3
        
        # Stack into 4-channel numpy array
        volume = np.stack([t1, t1ce, t2, flair], axis=0) # Shape: (4, H, W, D)
        
        # Convert to torch tensors
        volume_tensor = torch.tensor(volume, dtype=torch.float32)
        # Shape for mask should be (1, H, W, D) temporarily to use interpolate
        seg_tensor = torch.tensor(seg, dtype=torch.float32).unsqueeze(0)
        
        # Resize using F.interpolate (requires batch dim so shape should be (1, C, D, H, W))
        # Nifti loads as (W, H, D). We permute if necessary, but interpolation works on spatial dims.
        # F.interpolate expects (B, C, D, H, W).
        volume_tensor = volume_tensor.unsqueeze(0)
        seg_tensor = seg_tensor.unsqueeze(0)
        
        volume_resized = F.interpolate(volume_tensor, size=self.target_size, mode='trilinear', align_corners=False)
        seg_resized = F.interpolate(seg_tensor, size=self.target_size, mode='nearest')
        
        # Remove batch dim: (C, D, H, W)
        volume_resized = volume_resized.squeeze(0)
        # Squeeze batch and channel dims for segmentation mask: (D, H, W)
        seg_resized = seg_resized.squeeze(0).squeeze(0).long()
        
        if self.transform:
            volume_resized = self.transform(volume_resized)
            
        return volume_resized, seg_resized
        
    def load_nifti(self, path, is_mask=False):
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")
        img = nib.load(path)
        data = img.get_fdata()
        if is_mask:
            data = np.round(data).astype(np.uint8)
        return data
        
    def normalize(self, data):
        """Zero mean, unit variance normalization"""
        mask = data > 0
        if not np.any(mask):
            return data
        mean = data[mask].mean()
        std = data[mask].std()
        if std > 0:
            data = (data - mean) / std
        return data

# Quick test stub
if __name__ == "__main__":
    dataset = BraTS2020Dataset("d:/braintumor_segmentaion_using_difusion_model/data/BraTS2020_TrainingData")
    if len(dataset) > 0:
        vol, seg = dataset[0]
        print("Volume shape:", vol.shape)
        print("Mask shape:", seg.shape)
        print("Unique labels in mask:", torch.unique(seg))
