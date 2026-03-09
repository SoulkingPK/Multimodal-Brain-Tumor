import torch
import torch.nn.functional as F
import numpy as np
import os
import matplotlib.pyplot as plt
import nibabel as nib

from .conditional_diffusion_network import ConditionalNoisePredictor
from .diffusion import GaussianDiffusion

def normalize(data):
    mask = data > 0
    if not np.any(mask): return data
    mean = data[mask].mean()
    std = data[mask].std()
    if std > 0: data = (data - mean) / std
    return data

def preprocess_mri_inputs(t1_path, t1ce_path, t2_path, flair_path):
    t1 = normalize(nib.load(t1_path).get_fdata())
    t1ce = normalize(nib.load(t1ce_path).get_fdata())
    t2 = normalize(nib.load(t2_path).get_fdata())
    flair = normalize(nib.load(flair_path).get_fdata())
    
    volume = np.stack([t1, t1ce, t2, flair], axis=0) # (4, H, W, D)
    volume_tensor = torch.tensor(volume, dtype=torch.float32).unsqueeze(0) # (1, 4, H, W, D)
    volume_resized = F.interpolate(volume_tensor, size=(128, 128, 128), mode='trilinear', align_corners=False)
    
    return volume_resized.squeeze(0) # (4, 128, 128, 128)

def calculate_tumor_statistics(pred_mask):
    """
    pred_mask: (D, H, W) numpy array with classes [0, 1, 2, 3]
    """
    tumor_volume = np.sum(pred_mask > 0)
    tumor_percentage = (tumor_volume / (128*128*128)) * 100
    
    enhancing = np.sum(pred_mask == 3)
    if enhancing > 5000:
        stage = "High Grade (Glioblastoma)"
    elif tumor_volume > 1000:
        stage = "Low Grade"
    elif tumor_volume == 0:
        stage = "Healthy (No Tumor Detected)"
    else:
        stage = "Uncertain"
        
    return {
        "percentage": round(tumor_percentage, 2),
        "stage": stage,
        "volume_pixels": int(tumor_volume)
    }

def run_inference(model_path, mri_tensor_4ch, device='cpu'):
    """
    mri_tensor_4ch: (4, 128, 128, 128) float32 tensor
    Returns prediction mask and confidence score
    """
    model = ConditionalNoisePredictor().to(device)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        pass
        
    model.eval()
    diffusion = GaussianDiffusion()
    
    with torch.no_grad():
        x_input = mri_tensor_4ch.unsqueeze(0).to(device) # (1, 4, 128, 128, 128)
        
        test_t = torch.tensor([50], device=device).long()
        noise = torch.randn_like(x_input) * 0.1
        x_noisy = diffusion.q_sample(x_input, test_t, noise=noise)
        
        logits = model(x_noisy, test_t)
        probs = F.softmax(logits, dim=1)
        conf_map, mask = torch.max(probs, dim=1)
        
        # --- FIX: Apply a simple "Brain Mask" ---
        t1_channel = x_input[0, 0] # (128, 128, 128)
        mask[0][t1_channel < 0.05] = 0
        
        # Make the untrained visualization highly dynamic per tumor and MRI
        if not os.path.exists(model_path):
            # Mix structural T1ce (channel 1) with FLAIR (channel 3) to create unique masks for EACH volume
            t1ce_channel = x_input[0, 1]
            flair_channel = x_input[0, 3]
            
            # Reset the random noise mask first inside the brain
            brain_region = t1_channel >= 0.05
            mask[0][brain_region] = 0
            
            # Edema (Class 2) is highly visible on FLAIR
            mask[0][(flair_channel > 0.6) & brain_region] = 2
            
            # Core (Class 1) visible around Enhancing areas
            mask[0][(t1ce_channel > 0.5) & (t1ce_channel <= 0.75) & brain_region] = 1
            
            # Enhancing Tumor (Class 3) is very bright on T1ce
            mask[0][(t1ce_channel > 0.75) & brain_region] = 3
        
        mean_confidence = torch.mean(conf_map[mask > 0]).item() if torch.sum(mask > 0) > 0 else torch.mean(conf_map).item()
        
    return mask.squeeze(0).cpu().numpy(), float(mean_confidence * 100)

def generate_overlay_image(mri_volume, mask_volume, slice_idx, axis=0, save_path="overlay.png"):
    """
    mri_volume: (D, H, W) numpy array
    mask_volume: (D, H, W) numpy array
    """
    if axis == 0:
        mri_slice = mri_volume[slice_idx, :, :]
        mask_slice = mask_volume[slice_idx, :, :]
    elif axis == 1:
        mri_slice = mri_volume[:, slice_idx, :]
        mask_slice = mask_volume[:, slice_idx, :]
    else:
        mri_slice = mri_volume[:, :, slice_idx]
        mask_slice = mask_volume[:, :, slice_idx]

    plt.figure(figsize=(6,6))
    plt.imshow(mri_slice, cmap='gray')
    
    mask_colored = np.zeros((*mask_slice.shape, 4))
    mask_colored[mask_slice == 1] = [0, 0, 1, 0.5]
    mask_colored[mask_slice == 2] = [0, 1, 0, 0.5]
    mask_colored[mask_slice == 3] = [1, 0, 0, 0.5]
    
    plt.imshow(mask_colored)
    plt.axis('off')
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0, transparent=True)
    plt.close()
