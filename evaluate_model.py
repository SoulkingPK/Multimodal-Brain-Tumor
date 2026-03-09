import os
import torch
import torch.nn.functional as F
import numpy as np
import nibabel as nib
from tqdm import tqdm

from logic.conditional_diffusion_network import ConditionalNoisePredictor
from logic.diffusion import GaussianDiffusion
from logic.train import compute_brats_metrics

def evaluate_model(model_path, data_dir, num_samples=5, device='cuda'):
    print(f"Loading model from {model_path}...")
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = ConditionalNoisePredictor().to(device)
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    diffusion = GaussianDiffusion()

    patient_folders = sorted([d for d in os.listdir(data_dir) 
                      if os.path.isdir(os.path.join(data_dir, d)) and d.startswith("BraTS20")])
    
    # We will just evaluate on a random subset of whatever is available in the local folder
    np.random.shuffle(patient_folders)
    eval_folders = patient_folders[:num_samples]
    
    total_wt, total_tc, total_et = 0.0, 0.0, 0.0
    total_iou, total_acc, total_psnr, total_loss = 0.0, 0.0, 0.0, 0.0
    valid_samples = 0
    
    with torch.no_grad():
        for patient in tqdm(eval_folders, desc="Evaluating Patients"):
            patient_path = os.path.join(data_dir, patient)
            patient_id = patient.split('_')[-1]
            
            # Use dynamic extension finding like dataset.py
            def get_path(suffix):
                gz_path = os.path.join(patient_path, f"{patient}_{suffix}.nii.gz")
                if os.path.exists(gz_path): return gz_path
                return os.path.join(patient_path, f"{patient}_{suffix}.nii")
                
            try:
                t1_path = get_path("t1")
                t1ce_path = get_path("t1ce")
                t2_path = get_path("t2")
                flair_path = get_path("flair")
                seg_path = get_path("seg")
                
                # Preprocess volumes
                def normalize(data):
                    mask = data > 0
                    if not np.any(mask): return data
                    mean = data[mask].mean()
                    std = data[mask].std()
                    if std > 0: data = (data - mean) / std
                    return data
                    
                t1 = normalize(nib.load(t1_path).get_fdata())
                t1ce = normalize(nib.load(t1ce_path).get_fdata())
                t2 = normalize(nib.load(t2_path).get_fdata())
                flair = normalize(nib.load(flair_path).get_fdata())
                
                volume = np.stack([t1, t1ce, t2, flair], axis=0)
                volume_tensor = torch.tensor(volume, dtype=torch.float32).unsqueeze(0)
                volume_resized = F.interpolate(volume_tensor, size=(128, 128, 128), mode='trilinear')
                
                # Load ground truth mask
                seg_data = nib.load(seg_path).get_fdata()
                seg_data = np.round(seg_data).astype(np.uint8)
                seg_data[seg_data == 4] = 3
                seg_tensor = torch.tensor(seg_data, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                seg_resized = F.interpolate(seg_tensor, size=(128, 128, 128), mode='nearest')
                target = seg_resized.squeeze(0).squeeze(0).long().to(device)
                
                # Run Inference
                x_input = volume_resized.to(device)
                test_t = torch.tensor([50], device=device).long()
                noise = torch.randn_like(x_input) * 0.1
                x_noisy = diffusion.q_sample(x_input, test_t, noise=noise)
                
                logits = model(x_noisy, test_t)
                probs = F.softmax(logits, dim=1)
                _, pred_mask = torch.max(probs, dim=1)
                pred_mask = pred_mask.squeeze(0)
                
                # Fix Brain Mask out-of-bounds error
                t1_channel = x_input[0, 0]
                pred_mask[t1_channel < 0.05] = 0
                
                # Evaluate Dice
                pred_tensor = pred_mask.unsqueeze(0).unsqueeze(0)
                target_tensor = target.unsqueeze(0).unsqueeze(0)
                
                metrics = compute_brats_metrics(pred_tensor.cpu(), target_tensor.cpu())
                
                total_wt += metrics["Dice_WT"]
                total_tc += metrics["Dice_TC"]
                total_et += metrics["Dice_ET"]
                total_iou += metrics["IoU"]
                total_acc += metrics["Accuracy"]
                total_psnr += metrics["PSNR"]
                total_loss += metrics["Loss"]
                valid_samples += 1
                
            except Exception as e:
                print(f"Skipping {patient} due to error: {e}")
                
    if valid_samples > 0:
        avg_wt = total_wt / valid_samples
        avg_tc = total_tc / valid_samples
        avg_et = total_et / valid_samples
        avg_iou = total_iou / valid_samples
        avg_acc = total_acc / valid_samples
        avg_psnr = total_psnr / valid_samples
        avg_loss = total_loss / valid_samples
        
        print("\n" + "="*50)
        print(f"Global Validation Results (Average over {valid_samples} patients):")
        print(f"Whole Tumor (WT) Dice:  {avg_wt * 100:.2f}%")
        print(f"Tumor Core (TC) Dice:   {avg_tc * 100:.2f}%")
        print(f"Enhancing Core (ET) Dice: {avg_et * 100:.2f}%")
        print(f"Intersection over Union (IoU): {avg_iou * 100:.2f}%")
        print(f"Pixel Accuracy:         {avg_acc * 100:.2f}%")
        print(f"PSNR (Image Quality):   {avg_psnr:.2f} dB")
        print(f"Validation Loss (MSE):  {avg_loss:.4f}")
        print("="*50)
    else:
        print("No valid patients evaluated.")

if __name__ == "__main__":
    MODEL_PATH = "unet_diffusion_epochs_50.pth"
    DATA_DIR = os.path.join("data", "BraTS2020_TrainingData")
    
    # We set num_samples to 100 to evaluate every single patient you have downloaded!
    evaluate_model(MODEL_PATH, DATA_DIR, num_samples=100)
