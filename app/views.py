from django.shortcuts import render, redirect
from django.core.files.storage import FileSystemStorage
from django.conf import settings
import os
import uuid

# Import AI logic
from logic.inference import preprocess_mri_inputs, run_inference, calculate_tumor_statistics, generate_overlay_image
import nibabel as nib
import numpy as np

def index(request):
    return render(request, 'index.html')

def upload_scans(request):
    if request.method == 'POST':
        t1 = request.FILES.get('t1')
        t1ce = request.FILES.get('t1ce')
        t2 = request.FILES.get('t2')
        flair = request.FILES.get('flair')

        if not all([t1, t1ce, t2, flair]):
            return render(request, 'index.html', {'error': 'All 4 MRI modalities are required.'})

        fs = FileSystemStorage(location=os.path.join(settings.MEDIA_ROOT, 'uploads'))
        session_id = str(uuid.uuid4())
        
        # Save files while preserving original extensions
        def get_ext(f): return '.nii' if f.name.endswith('.nii') else '.nii.gz'
        
        t1_path = fs.save(f"{session_id}_t1{get_ext(t1)}", t1)
        t1ce_path = fs.save(f"{session_id}_t1ce{get_ext(t1ce)}", t1ce)
        t2_path = fs.save(f"{session_id}_t2{get_ext(t2)}", t2)
        flair_path = fs.save(f"{session_id}_flair{get_ext(flair)}", flair)
        
        t1_full = fs.path(t1_path)
        t1ce_full = fs.path(t1ce_path)
        t2_full = fs.path(t2_path)
        flair_full = fs.path(flair_path)

        try:
            # 0. Handle Optional Ground Truth
            seg = request.FILES.get('seg')
            dice_scores = None
            if seg:
                seg_path = fs.save(f"{session_id}_seg{get_ext(seg)}", seg)
                seg_full = fs.path(seg_path)
                
                # Load and preprocess the mask to match the 128x128x128 tensor
                seg_data = nib.load(seg_full).get_fdata()
                seg_data = np.round(seg_data).astype(np.uint8)
                seg_data[seg_data == 4] = 3 # Convert label 4 to 3
                
                import torch
                import torch.nn.functional as F
                seg_tensor = torch.tensor(seg_data, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                seg_resized = F.interpolate(seg_tensor, size=(128, 128, 128), mode='nearest')
                seg_resized = seg_resized.squeeze(0).squeeze(0).long()

            # 1. Preprocess
            mri_tensor_4ch = preprocess_mri_inputs(t1_full, t1ce_full, t2_full, flair_full)
            
            # 2. Inference
            # For demonstration, use random path. If no path, inference runs with random weights.
            model_path = os.path.join(settings.BASE_DIR, 'unet_diffusion_epochs_50.pth')
            mask, confidence = run_inference(model_path, mri_tensor_4ch)
            
            # Calculate Dice if Ground truth exists
            if seg:
                from logic.train import compute_brats_metrics
                # mask is (128, 128, 128) numpy array, seg_resized is (128, 128, 128) tensor
                pred_tensor = torch.tensor(mask).unsqueeze(0)
                target_tensor = seg_resized.unsqueeze(0)
                metrics = compute_brats_metrics(pred_tensor, target_tensor)
                dice_scores = {
                    'WT': round(metrics["Dice_WT"] * 100, 2),
                    'TC': round(metrics["Dice_TC"] * 100, 2),
                    'ET': round(metrics["Dice_ET"] * 100, 2)
                }
                extra_metrics = {
                    'IoU': round(metrics["IoU"] * 100, 2),
                    'Accuracy': round(metrics["Accuracy"] * 100, 2),
                    'PSNR': round(metrics["PSNR"], 2),
                    'Loss': round(metrics["Loss"], 4)
                }
            
            # 3. Stats
            stats = calculate_tumor_statistics(mask)
            if dice_scores:
                stats.update({'dice': dice_scores, 'extra_metrics': extra_metrics})
            
            # 4. Generate Overlays (Axial, Coronal, Sagittal)
            # We use T1 as the background
            t1_vol = nib.load(t1_full).get_fdata()
            # Normalize for display
            t1_vol = (t1_vol - t1_vol.min()) / (t1_vol.max() - t1_vol.min() + 1e-8)
            
            results_dir = os.path.join(settings.MEDIA_ROOT, 'results', session_id)
            os.makedirs(results_dir, exist_ok=True)
            
            # Pick middle slices based on the mask bounding box or just absolute middle
            # The mask shape is 128x128x128. Indices go from 0 to 127
            mid_d, mid_h, mid_w = [min(s // 2, s - 1) for s in mask.shape]

            axial_path = os.path.join(results_dir, "axial.png")
            coronal_path = os.path.join(results_dir, "coronal.png")
            sagittal_path = os.path.join(results_dir, "sagittal.png")
            
            # To match the tensor resizing, mask is 128x128x128 but t1_vol is original shape
            # So we should generate overlay using 128x128 resized t1 to match the mask
            t1_resized = mri_tensor_4ch[0].numpy() # First channel is T1
            t1_resized = (t1_resized - t1_resized.min()) / (t1_resized.max() - t1_resized.min() + 1e-8)

            generate_overlay_image(t1_resized, mask, slice_idx=mid_d, axis=0, save_path=axial_path)
            generate_overlay_image(t1_resized, mask, slice_idx=mid_h, axis=1, save_path=coronal_path)
            generate_overlay_image(t1_resized, mask, slice_idx=mid_w, axis=2, save_path=sagittal_path)

            request.session['results'] = {
                'session_id': session_id,
                'stats': stats,
                'confidence': confidence,
                'axial_url': f"{settings.MEDIA_URL}results/{session_id}/axial.png",
                'coronal_url': f"{settings.MEDIA_URL}results/{session_id}/coronal.png",
                'sagittal_url': f"{settings.MEDIA_URL}results/{session_id}/sagittal.png",
            }
            return redirect('results')
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            return render(request, 'index.html', {'error': str(e)})

    return redirect('index')

def results(request):
    results_data = request.session.get('results')
    if not results_data:
        return redirect('index')
    return render(request, 'results.html', context=results_data)
