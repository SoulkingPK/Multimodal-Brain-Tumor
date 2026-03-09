import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import math

from .dataset import BraTS2020Dataset
from .conditional_diffusion_network import ConditionalNoisePredictor
from .diffusion import GaussianDiffusion

def dice_score(pred, target, smooth=1e-5):
    """
    Computes Dice score for binary tensors.
    pred, target: (B, D, H, W) binary tensors
    """
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum()
    return (2. * intersection + smooth) / (union + smooth)

def compute_brats_metrics(pred_masks, targets):
    """
    pred_masks: (B, D, H, W) class indices [0, 1, 2, 3]
    targets: (B, D, H, W) class indices [0, 1, 2, 3]
    Returns a dictionary of Dice scores, IoU, Accuracy, PSNR, and Loss.
    """
    wt_pred = (pred_masks > 0).float()
    wt_target = (targets > 0).float()
    wt_dice = dice_score(wt_pred, wt_target).item()
    
    tc_pred = ((pred_masks == 1) | (pred_masks == 3)).float()
    tc_target = ((targets == 1) | (targets == 3)).float()
    tc_dice = dice_score(tc_pred, tc_target).item()
    
    et_pred = (pred_masks == 3).float()
    et_target = (targets == 3).float()
    et_dice = dice_score(et_pred, et_target).item()
    
    # Advanced Metrics
    # 1. Intersection over Union (IoU)
    intersection = (wt_pred * wt_target).sum()
    union = wt_pred.sum() + wt_target.sum() - intersection
    iou = ((intersection + 1e-5) / (union + 1e-5)).item()
    
    # 2. Accuracy
    correct = (pred_masks == targets).float().sum().item()
    total = torch.numel(pred_masks)
    accuracy = correct / total
    
    # 3. PSNR and Loss (MSE)
    mse_loss = torch.mean((pred_masks.float() - targets.float()) ** 2).item()
    if mse_loss == 0:
        psnr = 100.0
    else:
        psnr = 20 * math.log10(3.0) - 10 * math.log10(mse_loss)
        
    return {
        "Dice_WT": wt_dice,
        "Dice_TC": tc_dice,
        "Dice_ET": et_dice,
        "IoU": iou,
        "Accuracy": accuracy,
        "PSNR": psnr,
        "Loss": mse_loss
    }

def train(data_dir, epochs=50, batch_size=1, lr=0.0003, device='cuda'):
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    dataset = BraTS2020Dataset(data_dir)
    # Small batch size due to 3D volume (128x128x128) memory footprint
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    model = ConditionalNoisePredictor(in_channels=4, out_channels=4).to(device)
    diffusion = GaussianDiffusion(timesteps=1000)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        
        with tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}") as pbar:
            for volumes, masks in pbar:
                volumes, masks = volumes.to(device), masks.to(device)
                
                optimizer.zero_grad()
                
                # Sample random timestep t for each item in the batch
                t = torch.randint(0, diffusion.timesteps, (volumes.shape[0],), device=device).long()
                
                # Forward pass & loss
                loss = diffusion.p_losses(model, volumes, t, masks, criterion=criterion)
                
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                pbar.set_postfix({'loss': loss.item()})
                
        # Optional validation or metric computation here
        print(f"Epoch {epoch+1} Average Loss: {epoch_loss/len(dataloader):.4f}")
        
    # Save a single final model fully trained weights file at the very end
    final_model_path = f"unet_diffusion_epochs_{epochs}.pth"
    torch.save(model.state_dict(), final_model_path)
    print(f"Training Complete. Synced weights saved solely to: {final_model_path}")

if __name__ == "__main__":
    train("d:/braintumor_segmentaion_using_difusion_model/data/BraTS2020_TrainingData", epochs=40)
