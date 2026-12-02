#Complete build of UNet model
import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)

class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_channels, out_channels)
        

    def forward(self, x):
        x = self.pool(x)
        return self.conv(x)

class Up(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 1):
        super().__init__()
        # encoder 
        self.inc = DoubleConv(in_channels, 64)   # 64 @ 224
        self.down1 = Down(64, 128)               # 128 @ 112
        self.down2 = Down(128, 256)              # 256 @ 56
        self.down3 = Down(256, 512)              # 512 @ 28
        self.down4 = Down(512, 1024)             # 1024 @ 14  (bottleneck)
        # decoder 
        self.up1 = Up(1024, 512)                 
        self.up2 = Up(512, 256)                  
        self.up3 = Up(256, 128)                  
        self.up4 = Up(128, 64)                   
        self.outc = nn.Conv2d(64, out_channels, kernel_size=1)  # 1 @ 224

    def forward(self, x):
        x1 = self.inc(x)        # save each encoder output...
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)     # bottleneck
        x = self.up1(x5, x4)    
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)