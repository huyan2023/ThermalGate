"""ThermalU-Net architecture used by the ChipTherm reference model.

Adapted from roboco-io/chiplet-thermal-field-prediction (Apache-2.0).
"""
from torch import nn
from torch.nn import functional as F


def block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.ReLU(),
    )


class ThermalUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = block(8, 16)
        self.middle = block(16, 32)
        self.bridge = block(32, 64)
        self.up_middle = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.decode_middle = block(64, 32)
        self.up_full = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.decode_full = block(32, 16)
        self.out = nn.Conv2d(16, 1, 1)
        self.pool = nn.AvgPool2d(2)

    def forward(self, density, size):
        density = density.reshape(-1, 1, 64, 64)
        dimensions = size[:, :, None, None].expand(-1, -1, 64, 64) / 50
        axis = torch.linspace(-1, 1, 64, device=density.device)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        coordinates = torch.stack((x, y)).expand(len(size), -1, -1, -1)
        cell_area = (size[:, 0] * size[:, 1]).reshape(-1, 1, 1, 1) / 64**2
        total_power = density.sum(dim=(2, 3), keepdim=True) * cell_area
        global_power = torch.log1p(total_power).expand_as(density)
        neighborhood_density = []
        for width in (9, 33):
            padding = width // 2
            horizontal = F.avg_pool2d(
                density, (1, width), stride=1, padding=(0, padding), count_include_pad=False)
            local_mean = F.avg_pool2d(
                horizontal, (width, 1), stride=1, padding=(padding, 0), count_include_pad=False)
            neighborhood_density.append(torch.log1p(local_mean))
        full = self.encoder(torch.cat(
            (torch.log1p(density), *neighborhood_density, global_power, dimensions, coordinates), dim=1))
        middle = self.middle(self.pool(full))
        bridge = self.bridge(self.pool(middle))
        mid = self.decode_middle(torch.cat((self.up_middle(bridge), middle), dim=1))
        decoded = self.decode_full(torch.cat((self.up_full(mid), full), dim=1))
        return (self.out(decoded) * 50 + 350).reshape(-1, 1, 64, 64)


import torch
