import torch
import torch.nn as nn
import torch.nn.functional as F

#Using Residual Blocks as it solves the problem of Vanishing Gradient to some extent
#Also instead of learning the outputs it learns the difference(residuals) between the output and the input
#This lets us learn for more layers and skip connections provides direct path for gradient
#The resultant image from the residual blocks contains the same number of channels as the input image
#The value of the scale results in how much does the residual block contributes
#channels → channels - same number of input/output channels
#padding=1 - This adds 1 pixel border to maintain spatial size
#Output height: (32 + 2×1 - 3) / 1 + 1 = 32 
#Output width:  (32 + 2×1 - 3) / 1 + 1 = 32
#Output: (B, 64, 32, 32)  # Shape preserved

class ResidualBlock(nn.Module):
    def __init__(self, channels, scale=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.scale = scale

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        return x + out * self.scale


#feature_dim=64 - Number of feature channels in network
#number of res_blocks=6 - How many residual blocks in main trunk
#upscale_factor=4 - Upscale ratio (32→128 is 4×)
class SuperResolutionModel(nn.Module):
    def __init__(self, num_channels=3, feature_dim=64, num_res_blocks=6, upscale_factor=4):
        
        super().__init__()

        self.upscale_factor = upscale_factor

        self.use_bicubic_skip = True
        
        #Early feature extraction
        self.conv_in = nn.Conv2d(num_channels, feature_dim, 5, padding=2)
        
        #Purpose: Extract low-level features
        #The shape of the image remains same but the feature is refined with the help of 
        #residual blocks
        self.early_res = nn.Sequential(
            ResidualBlock(feature_dim),
            ResidualBlock(feature_dim),
            ResidualBlock(feature_dim)
        )

        #Main residual trunk
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(feature_dim) for _ in range(num_res_blocks)]
        )
        
        #Final processing before upsampling
        #Combines features from all residual blocks
        self.conv_mid = nn.Conv2d(feature_dim, feature_dim, 3, padding=1)

        #Upsampling (2×2 PixelShuffle, twice)
        #Main stage of Upsampling which is done by PixelShuffle method which rearranges channels into Spatial Dimensions
        #Doing it twice
        self.up1 = nn.Sequential(
            nn.Conv2d(feature_dim, feature_dim * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.ReLU(inplace=True)
        )

        self.up2 = nn.Sequential(
            nn.Conv2d(feature_dim, feature_dim * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.ReLU(inplace=True)
        )

        #Output RGB
        self.conv_out = nn.Conv2d(feature_dim, num_channels, 3, padding=1)

    def forward(self, x):
        # Early extraction
        shallow = self.conv_in(x)
        shallow = self.early_res(shallow)

        # Residual trunk + long skip
        res = self.res_blocks(shallow)
        res = self.conv_mid(res) + shallow

        # Upscale
        up = self.up1(res)
        up = self.up2(up)

        out = self.conv_out(up)

        # Blend with bicubic for stability
        if self.use_bicubic_skip:
            base = F.interpolate(
                x, scale_factor=self.upscale_factor, mode="bicubic", align_corners=False
            )
            return base + 0.1 * out
        else:
            return out  