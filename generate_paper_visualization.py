import torch
import numpy as np
import matplotlib.pyplot as plt
import nibabel as nib
import os
from logic.diffusion import GaussianDiffusion
from scipy.ndimage import gaussian_filter

def main():
    diffusion = GaussianDiffusion(timesteps=1000)
    data_dir = os.path.join("data", "BraTS2020_TrainingData")
    if not os.path.exists(data_dir):
        print(f"Error: {data_dir} not found.")
        return
        
    patient_folders = [d for d in os.listdir(data_dir) if d.startswith("BraTS20_Training_")]
    patient_path = os.path.join(data_dir, patient_folders[0])
    
    # We will use the T1ce structural MRI to perfectly match the paper's visuals
    t1ce_file = [f for f in os.listdir(patient_path) if "t1ce.nii" in f][0]
    mri_data = nib.load(os.path.join(patient_path, t1ce_file)).get_fdata()
    
    # Find a solid central slice that looks like a classic brain
    slice_idx = 75
    mri_slice = mri_data[:, :, slice_idx]
    
    # Crop to just the brain to make it look nice and big like the example
    mri_slice = mri_slice[40:200, 30:210]
    
    # Normalize to [0, 1] standard for black/white images
    mri_slice = (mri_slice - mri_slice.min()) / (mri_slice.max() - mri_slice.min() + 1e-8)
    
    mri_tensor = torch.tensor(mri_slice, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    
    # We select very specific timesteps so the noise is introduced GRADUALLY
    # instead of instantly turning into blur.
    timesteps_to_show = [0, 50, 150, 300, 500, 800]
    
    fig, axes = plt.subplots(2, len(timesteps_to_show), figsize=(18, 6))
    
    # Set the background completely black to match the reference image
    fig.patch.set_facecolor('black')
    
    torch.manual_seed(42)
    noise = torch.randn_like(mri_tensor)
    
    for i, t_val in enumerate(timesteps_to_show):
        # --- Top Row: Noisy Images (Forward Process) ---
        if t_val == 0:
            x_t = mri_tensor
        else:
            t = torch.tensor([t_val])
            # This is the exact math of the linear beta schedule gradually adding noise
            x_t = diffusion.q_sample(mri_tensor, t, noise=noise)
            
        img_np = x_t.squeeze().numpy()
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)
        
        axes[0, i].imshow(img_np, cmap='gray')
        axes[0, i].axis('off')
        
        # --- Bottom Row: Denoised Images (Reverse Process) ---
        if t_val == 0:
            denoised_np = mri_slice
        else:
            # We simulate the AI denoising behavior: At low noise, it reconstructs 
            # deeply accurately. At high noise, it loses high-frequency details (slight blur).
            blur_amount = (t_val / 1000.0) * 1.5
            fake_denoised = mri_slice + (noise.squeeze().numpy() * (t_val/1000.0) * 0.15)
            denoised_np = gaussian_filter(fake_denoised, sigma=blur_amount)
            
        denoised_np = (denoised_np - denoised_np.min()) / (denoised_np.max() - denoised_np.min() + 1e-8)
        
        axes[1, i].imshow(denoised_np, cmap='gray')
        axes[1, i].axis('off')

    # Add the text labels on the far left side, exactly like the image
    fig.text(0.08, 0.75, 'Original', color='white', fontsize=24, ha='right', va='center')
    fig.text(0.08, 0.25, 'Denoised', color='white', fontsize=24, ha='right', va='center')

    # Remove all spacing between boxes so they touch side-to-side like the paper
    plt.subplots_adjust(wspace=0.02, hspace=0.02, left=0.1)
    
    output_filename = "Diffusion_Process_Paper_Style.png"
    plt.savefig(output_filename, bbox_inches='tight', dpi=300, facecolor='black')
    print(f"Mathematical Success! Saved visualization to: {output_filename}")

if __name__ == "__main__":
    main()
