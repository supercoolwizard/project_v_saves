import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, in_planes, out_planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv3d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=True)
        self.inst_norm1 = nn.InstanceNorm3d(out_planes, eps=1e-05, affine=True)
        self.leaky_relu = nn.LeakyReLU(inplace=True)
        self.conv2 = nn.Conv3d(out_planes, out_planes, kernel_size=3, stride=1, padding=1, bias=True)
        self.inst_norm2 = nn.InstanceNorm3d(out_planes, eps=1e-05, affine=True)
        
        # Shortcut connection for residual learning
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != out_planes:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_planes, out_planes, kernel_size=1, stride=stride, bias=True),
                nn.InstanceNorm3d(out_planes, eps=1e-05, affine=True)
            )

    def forward(self, x):
        out = self.leaky_relu(self.inst_norm1(self.conv1(x)))
        out = self.inst_norm2(self.conv2(out))
        out += self.shortcut(x)
        out = self.leaky_relu(out)
        return out


class VesuviusResidualUNet(nn.Module):
    def __init__(self):
        super().__init__()
        # features_per_stage: [32, 64, 128, 256, 320, 320]
        # n_blocks_per_stage: [1, 3, 4, 6, 6, 6]
        
        # --- Encoder ---
        self.enc1 = self._make_layer(1, 32, 1, stride=1)
        self.enc2 = self._make_layer(32, 64, 3, stride=2)
        self.enc3 = self._make_layer(64, 128, 4, stride=2)
        self.enc4 = self._make_layer(128, 256, 6, stride=2)
        self.enc5 = self._make_layer(256, 320, 6, stride=2)
        self.enc6 = self._make_layer(320, 320, 6, stride=2)

        # --- Decoder ---
        # strides: [2, 2, 2, 2, 2] (Up-sampling)
        self.up5 = nn.ConvTranspose3d(320, 320, kernel_size=2, stride=2)
        self.dec5 = nn.Conv3d(640, 320, kernel_size=3, padding=1) # concat 320+320

        self.up4 = nn.ConvTranspose3d(320, 256, kernel_size=2, stride=2)
        self.dec4 = nn.Conv3d(512, 256, kernel_size=3, padding=1)

        self.up3 = nn.ConvTranspose3d(256, 128, kernel_size=2, stride=2)
        self.dec3 = nn.Conv3d(256, 128, kernel_size=3, padding=1)

        self.up2 = nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2)
        self.dec2 = nn.Conv3d(128, 64, kernel_size=3, padding=1)

        self.up1 = nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2)
        self.dec1 = nn.Conv3d(64, 32, kernel_size=3, padding=1)

        self.final_conv = nn.Conv3d(32, 1, kernel_size=1) # Binary segmentation

    def _make_layer(self, in_planes, out_planes, blocks, stride):
        layers = []
        layers.append(ResidualBlock(in_planes, out_planes, stride))
        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_planes, out_planes, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        # Encoder path
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)
        e6 = self.enc6(e5)

        # Decoder path with skip connections
        d5 = self.up5(e6)
        d5 = torch.cat([d5, e5], dim=1)
        d5 = self.dec5(d5)

        d4 = self.up4(d5)
        d4 = torch.cat([d4, e4], dim=1)
        d4 = self.dec4(d4)

        d3 = self.up3(d4)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        return self.final_conv(d1)