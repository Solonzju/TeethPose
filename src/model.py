"""PointNet pose regression with an optional data-derived coordinate frame."""
import torch
from torch import nn
from torch.nn import functional as F


def rotation_6d(values):
    first, second = values.split(3, dim=-1)
    x = F.normalize(first, dim=-1)
    y = F.normalize(second - (x * second).sum(dim=-1, keepdim=True) * x, dim=-1)
    z = torch.cross(x, y, dim=-1)
    return torch.stack((x, y, z), dim=-1)


def pca_frame(points):
    centered = points - points.mean(dim=1, keepdim=True)
    _, axes = torch.linalg.eigh(centered.transpose(1, 2) @ centered)
    middle = axes[:, :, 1]
    normal = axes[:, :, 0]
    skew = ((centered @ axes) ** 3).mean(dim=1)
    middle = middle * torch.where(skew[:, 1:2] < 0, -1, 1)
    normal = normal * torch.where(skew[:, 0:1] < 0, -1, 1)
    wide = torch.cross(middle, normal, dim=1)
    return torch.stack((wide, middle, normal), dim=-1)


class PoseNet(nn.Module):
    def __init__(self, frame="pca"):
        super().__init__()
        self.frame = frame
        layers = []
        for inputs, outputs in ((3, 48), (48, 64), (64, 128), (128, 192)):
            layers += [nn.Conv1d(inputs, outputs, 1, bias=False), nn.BatchNorm1d(outputs), nn.ReLU()]
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(384, 256, bias=False), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Linear(256, 128, bias=False), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 6),
        )
        with torch.no_grad():
            self.head[-1].bias.copy_(torch.tensor([1., 0., 0., 0., 1., 0.]))

    def forward(self, points, point_indices):
        if self.frame == "pca":
            basis = pca_frame(points)
            selected = points[:, point_indices] @ basis
        else:
            selected = points[:, point_indices]
        features = self.features(selected.transpose(1, 2).contiguous())
        pooled = torch.cat((features.amax(dim=-1), features.mean(dim=-1)), dim=1)
        rotation = rotation_6d(self.head(pooled))
        if self.frame == "pca":
            rotation = rotation @ basis.transpose(1, 2)
        return rotation


def random_rotations(count, generator, device):
    # Normalize a Gaussian four-vector to get a uniform unit quaternion (x,y,z,w).
    x, y, z, w = F.normalize(torch.randn(count, 4, generator=generator, device=device), dim=1).T
    entries = (
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y),
    )
    return torch.stack(entries, dim=1).reshape(count, 3, 3)


def error_degrees(prediction, target):
    relative = prediction @ target.transpose(-2, -1)
    cosine = (relative.diagonal(dim1=-1, dim2=-2).sum(dim=-1) - 1) * 0.5
    return cosine.clamp(-1, 1).acos().rad2deg()
