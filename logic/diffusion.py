import torch
import torch.nn.functional as F
from tqdm import tqdm

def linear_beta_schedule(timesteps):
    beta_start = 0.0001
    beta_end = 0.02
    return torch.linspace(beta_start, beta_end, timesteps)

class GaussianDiffusion:
    def __init__(self, timesteps=1000):
        self.timesteps = timesteps
        self.betas = linear_beta_schedule(timesteps)
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, axis=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)
        
        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)
        
        # calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = self.betas * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod)

    def extract(self, a, t, x_shape):
        """Extract elements from array a given by indices t, and reshape them to x_shape."""
        b, *_ = t.shape
        out = a.gather(-1, t)
        return out.reshape(b, *((1,) * (len(x_shape) - 1)))

    def q_sample(self, x_start, t, noise=None):
        """Forward pass: Add noise to the image."""
        if noise is None:
            noise = torch.randn_like(x_start)
            
        sqrt_alphas_cumprod_t = self.extract(self.sqrt_alphas_cumprod.to(t.device), t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = self.extract(self.sqrt_one_minus_alphas_cumprod.to(t.device), t, x_start.shape)
        
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def p_losses(self, model, x_start, t, target_mask, criterion=None):
        """
        Calculates loss for a given timestep t.
        Input x_start: clear MRI
        We add noise to x_start to get x_noisy.
        Model takes (x_noisy, t) and predicts the clean segmentation target_mask.
        """
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise=noise)

        # Predict the mask
        predicted_mask_logits = model(x_noisy, t)
        
        if criterion is None:
            # target_mask is (B, D, H, W) with class indices [0, 1, 2, 3]
            criterion = torch.nn.CrossEntropyLoss()
            
        loss = criterion(predicted_mask_logits, target_mask)
        return loss

    def p_sample(self, model, x, t):
        """Standard Reverse Process step (if we were generating the image).
        However, since our model predicts the mask directly from the noisy MRI,
        for inference, we just add slight noise to the MRI and do a single forward pass
        to get the segmentation mask (as requested by user).
        """
        pass
