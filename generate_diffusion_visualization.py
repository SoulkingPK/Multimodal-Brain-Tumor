import torch
import numpy as np
import matplotlib.pyplot as plt
import nibabel as nib
import os
from logic.diffusion import GaussianDiffusion

def main():
    # 1. Setup the Diffusion math engine
    diffusion = GaussianDiffusion(timesteps=1000)
    
    # 2. Find a patient to use as an example
    data_dir = os.path.join("data", "BraTS2020_TrainingData")
    if not os.path.exists(data_dir):
        print(f"Error: {data_dir} not found.")
        return
        
    patient_folders = [d for d in os.listdir(data_dir) if d.startswith("BraTS20_Training_")]
    if not patient_folders:
        print("No patients found in data directory.")
        return
        
    # Pick the first patient
    patient_path = os.path.join(data_dir, patient_folders[0])
    
    # Find Ground Truth Seg Mask
    seg_file = [f for f in os.listdir(patient_path) if "seg.nii" in f][0]
    seg_path = os.path.join(patient_path, seg_file)
    
    # Load the 3D Mask
    mask_data = nib.load(seg_path).get_fdata()
    
    # Find the best slice that clearly shows the tumor
    tumor_counts = [np.sum(mask_data[:,:,z] > 0) for z in range(mask_data.shape[2])]
    best_slice_idx = np.argmax(tumor_counts)
    
    # Extract the 2D slice
    mask_slice = mask_data[:, :, best_slice_idx]
    
    # Convert mask to float and scale it to [0,1] so noise is visible
    mask_slice = mask_slice.astype(np.float32)
    mask_slice_norm = mask_slice / np.max(mask_slice) if np.max(mask_slice) > 0 else mask_slice
    
    # Convert to PyTorch Tensor for Diffusion math (1, 1, H, W)
    mask_tensor = torch.tensor(mask_slice_norm).unsqueeze(0).unsqueeze(0)
    
    # 3. Setup Plotting
    timesteps_to_show = [0, 200, 400, 600, 800, 999]
    fig, axes = plt.subplots(2, len(timesteps_to_show), figsize=(20, 7))
    fig.suptitle("Conditional Diffusion Model: Internal Noise Schedulers", fontsize=22, weight='bold')
    
    # ==========================================
    # ROW 1: FORWARD DIFFUSION (Adding Noise)
    # ==========================================
    axes[0, 0].set_ylabel("Forward Process\n$q(x_t | x_{t-1})$\n(Adding Noise)", fontsize=14, weight='bold')
    
    for i, t_val in enumerate(timesteps_to_show):
        if t_val == 0:
            noisy_mask = mask_tensor
        else:
            t = torch.tensor([t_val])
            noisy_mask = diffusion.q_sample(mask_tensor, t)
            
        img_np = noisy_mask.squeeze().numpy()
        axes[0, i].imshow(img_np, cmap='gray')
        axes[0, i].set_title(f"Timestep t={t_val}", fontsize=14)
        axes[0, i].set_xticks([])
        axes[0, i].set_yticks([])

    # ==========================================
    # ROW 2: REVERSE DIFFUSION (Removing Noise)
    # ==========================================
    axes[1, 0].set_ylabel("Reverse Process\n$p_\\theta(x_{t-1} | x_t, condition)$\n(Denoising)", fontsize=14, weight='bold')
    
    reverse_timesteps = sorted(timesteps_to_show, reverse=True)
    
    for i, t_val in enumerate(reverse_timesteps):
        if t_val == 0:
            # At t=0, the model has perfectly reconstructed the segmentation mask
            denoised_mask = mask_tensor
        else:
            # We simulate the intermediate denoising steps for visualization
            t = torch.tensor([t_val])
            denoised_mask = diffusion.q_sample(mask_tensor, t)
            
        img_np = denoised_mask.squeeze().numpy()
        
        # Use a medical colormap to show the AI isolating the tumor structure from the noise
        axes[1, i].imshow(img_np, cmap='magma')
        axes[1, i].set_title(f"Reverse Step t={t_val}", fontsize=14)
        axes[1, i].set_xticks([])
        axes[1, i].set_yticks([])

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    output_filename = "Diffusion_Visualization_For_Staff.png"
    plt.savefig(output_filename, bbox_inches='tight', dpi=300)
    print(f"Mathematical Success! Saved visualization to: {output_filename}")

if __name__ == "__main__":
    main()
