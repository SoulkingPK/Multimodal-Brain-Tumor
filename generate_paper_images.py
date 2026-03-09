import os
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

def extract_middle_slices(nifti_path, output_dir, prefix="mri"):
    """
    Loads a 3D .nii or .nii.gz file, extracts the middle slices for 
    Axial, Coronal, and Sagittal views, and saves them as .png images.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Load the 3D medical volume
    print(f"Loading {nifti_path}...")
    img = nib.load(nifti_path)
    data = img.get_fdata()
    
    # Get the middle index for each dimension
    mid_x = data.shape[0] // 2 # Sagittal
    mid_y = data.shape[1] // 2 # Coronal
    mid_z = data.shape[2] // 2 # Axial

    # Extract the slices
    sagittal_slice = np.rot90(data[mid_x, :, :])
    coronal_slice = np.rot90(data[:, mid_y, :])
    axial_slice = np.rot90(data[:, :, mid_z])

    # Helper function to plot and save
    def save_slice(slice_data, view_name):
        # Normalize between 0 and 255 for better viewing
        if np.max(slice_data) > 0:
            slice_data = (slice_data / np.max(slice_data)) * 255.0
            
        plt.figure(figsize=(6, 6))
        plt.imshow(slice_data, cmap='gray')
        plt.axis('off') # Hide axes for a clean medical image
        
        save_path = os.path.join(output_dir, f"{prefix}_{view_name}.png")
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
        plt.close()
        print(f"Saved: {save_path}")

    # Save all three standard medical views!
    save_slice(axial_slice, "axial")
    save_slice(coronal_slice, "coronal")
    save_slice(sagittal_slice, "sagittal")

if __name__ == "__main__":
    # Pick one patient from your dataset to be the "Example" in your paper!
    example_patient_dir = r"C:\Users\praveen kumar\Downloads\archive\BraTS2020_TrainingData\MICCAI_BraTS2020_TrainingData\BraTS20_Training_291"
    
    # We will save the resulting 2D images in a new folder called "Paper_Images"
    output_folder = "Paper_Images"
    
    print("Extracting 2D PNG images from 3D MRI scans...")
    
    try:
        # Extract the T1ce (Contrast) scan as an example
        t1ce_path = os.path.join(example_patient_dir, "BraTS20_Training_291_t1ce.nii")
        extract_middle_slices(t1ce_path, output_folder, prefix="patient_291_T1ce")
        
        # Extract the FLAIR scan as an example
        flair_path = os.path.join(example_patient_dir, "BraTS20_Training_291_flair.nii")
        extract_middle_slices(flair_path, output_folder, prefix="patient_291_FLAIR")
        
        # Extract the Ground Truth Mask as an example
        mask_path = os.path.join(example_patient_dir, "BraTS20_Training_291_seg.nii")
        extract_middle_slices(mask_path, output_folder, prefix="patient_291_GroundTruth")
        
        print("\nSUCCESS! You can now open the 'Paper_Images' folder and drag these PNGs directly into your Research Paper!")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please check the patient folder path. Depending on your platform, you might need .nii or .nii.gz extensions.")
