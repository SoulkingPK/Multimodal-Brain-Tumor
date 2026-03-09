import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class Block3D(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim, up=False):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        if up:
            self.conv1 = nn.Conv3d(2 * in_ch, out_ch, 3, padding=1)
            self.transform = nn.ConvTranspose3d(out_ch, out_ch, 4, 2, 1)
        else:
            self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=1)
            self.transform = nn.Conv3d(out_ch, out_ch, 4, 2, 1)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1)
        self.bnorm1 = nn.BatchNorm3d(out_ch)
        self.bnorm2 = nn.BatchNorm3d(out_ch)
        self.relu = nn.ReLU()
        
    def forward(self, x, t):
        h = self.bnorm1(self.relu(self.conv1(x)))
        time_emb = self.relu(self.time_mlp(t))
        time_emb = time_emb[(...,) + (None,) * 3] # Expand dim to (B, C, 1, 1, 1)
        h = h + time_emb
        h = self.bnorm2(self.relu(self.conv2(h)))
        out = self.transform(h)
        return out, h # return out and skip connection

class ConditionalNoisePredictor(nn.Module):
    def __init__(self, in_channels=4, out_channels=4, time_emb_dim=128):
        super().__init__()
        # Time embedding
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU()
        )
        
        # We start with 32 filters to keep it computationally viable for 128x128x128
        self.down1 = Block3D(in_channels, 32, time_emb_dim) # out: 64, h: 32
        self.down2 = Block3D(32, 64, time_emb_dim)  # out: 128, h: 64
        self.down3 = Block3D(64, 128, time_emb_dim) # out: 256, h: 128
        
        # Bottleneck
        self.bot1 = nn.Conv3d(128, 256, 3, padding=1)
        self.bot2 = nn.Conv3d(256, 128, 3, padding=1)
        self.bot_bn = nn.BatchNorm3d(128)
        
        # Upsampling
        self.up1 = Block3D(128, 64, time_emb_dim, up=True)
        self.up2 = Block3D(64, 32, time_emb_dim, up=True)
        self.up3 = Block3D(32, 16, time_emb_dim, up=True)
        
        # Final conv
        self.outc = nn.Conv3d(16, out_channels, 1)
        
    def forward(self, x, timestep):
        t = self.time_mlp(timestep)
        
        x, skip1 = self.down1(x, t)
        x, skip2 = self.down2(x, t)
        x, skip3 = self.down3(x, t)
        
        x = F.relu(self.bot1(x))
        x = F.relu(self.bot_bn(self.bot2(x)))
        
        # Interpolate bottleneck to match skip3 shape, since spatial dimensions might be slightly off.
        x = F.interpolate(x, size=skip3.shape[2:], mode='trilinear', align_corners=False)
        x = torch.cat((x, skip3), dim=1)
        x, _ = self.up1(x, t)

        x = F.interpolate(x, size=skip2.shape[2:], mode='trilinear', align_corners=False)
        x = torch.cat((x, skip2), dim=1)
        x, _ = self.up2(x, t)

        x = F.interpolate(x, size=skip1.shape[2:], mode='trilinear', align_corners=False)
        x = torch.cat((x, skip1), dim=1)
        _, x = self.up3(x, t)

        return self.outc(x)

if __name__ == '__main__':
    model = ConditionalNoisePredictor()
    x = torch.randn(1, 4, 128, 128, 128)
    t = torch.tensor([50])
    y = model(x, t)
    print("Output shape:", y.shape) # Should be (1, 4, 128, 128, 128)
