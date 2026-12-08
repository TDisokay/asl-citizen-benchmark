"""Model Initializations for ASL Citizen ISLR.

Provides model builders for 3D ResNet-18, Video Swin Transformer (Tiny),
and a custom Spatial-Temporal Graph Convolutional Network (ST-GCN).
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn

NUM_CLASSES: int = 2_731
N_KEYPOINTS: int = 75
SKEL_C_IN: int = 3  # x, y, confidence


def build_r3d18(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """Builds a 3D ResNet-18 model.

    Args:
        num_classes: Number of output classes.
        pretrained: If True, loads Kinetics-400 pretrained weights.

    Returns:
        Configured nn.Module with input shape (B, 3, 32, 112, 112) -> (B, num_classes).
    """
    try:
        from torchvision.models.video import r3d_18, R3D_18_Weights
    except ImportError as e:
        raise ImportError(
            "torchvision >= 0.13 is required for R3D-18. "
            "Install with: pip install torchvision"
        ) from e

    weights = R3D_18_Weights.KINETICS400_V1 if pretrained else None
    model = r3d_18(weights=weights)

    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    nn.init.trunc_normal_(model.fc.weight, std=0.02)
    nn.init.zeros_(model.fc.bias)

    return model


def build_video_swin_t(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """Builds a Video Swin Transformer-Tiny model.

    Args:
        num_classes: Number of output classes.
        pretrained: If True, loads Kinetics-400 pretrained weights.

    Returns:
        Configured nn.Module with input shape (B, 3, 32, 224, 224) -> (B, num_classes).
    """
    try:
        from torchvision.models.video import swin3d_t, Swin3D_T_Weights
        weights = Swin3D_T_Weights.KINETICS400_V1 if pretrained else None
        model = swin3d_t(weights=weights)

        in_features = model.head.in_features
        model.head = nn.Linear(in_features, num_classes)
        nn.init.trunc_normal_(model.head.weight, std=0.02)
        nn.init.zeros_(model.head.bias)
        return model

    except (ImportError, AttributeError):
        raise ImportError(
            "Video Swin-T not found. Install torchvision >= 0.15 with Kinetics weights:\n"
            "  pip install torchvision --upgrade\n"
            "Or install pytorchvideo:\n"
            "  pip install pytorchvideo"
        )


def _build_adjacency_matrix() -> torch.Tensor:
    """Constructs the 75-node skeleton graph adjacency matrix for ST-GCN.

    Partitions:
        0 - root (self-loops)
        1 - centripetal (edges toward root / center of mass)
        2 - centrifugal (edges away from root / center of mass)

    Returns:
        A stacked adjacency tensor of shape (3, N, N).
    """
    N = N_KEYPOINTS
    edges: List[Tuple[int, int]] = []

    # Pose upper-body skeleton (12 joints, indices 0-11)
    pose_edges = [
        (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
        (5, 7), (4, 8), (5, 9), (4, 10), (5, 11),
    ]
    edges.extend(pose_edges)

    # Hand connections pattern
    hand_connections = [
        (0,1), (1,2), (2,3), (3,4),          # thumb
        (0,5), (5,6), (6,7), (7,8),          # index
        (0,9), (9,10), (10,11), (11,12),     # middle
        (0,13), (13,14), (14,15), (15,16),   # ring
        (0,17), (17,18), (18,19), (19,20),   # pinky
        (5,9), (9,13), (13,17),              # palm cross-links
    ]

    # Left hand (21 joints, indices 12..32)
    lh_base = 12
    for a, b in hand_connections:
        edges.append((lh_base + a, lh_base + b))
    edges.append((4, lh_base))  # pose left wrist <-> hand wrist

    # Right hand (21 joints, indices 33..53)
    rh_base = 33
    for a, b in hand_connections:
        edges.append((rh_base + a, rh_base + b))
    edges.append((5, rh_base))  # pose right wrist <-> hand wrist

    # Face contour (21 joints, indices 54..74, ring)
    fc_base = 54
    for i in range(21):
        edges.append((fc_base + i, fc_base + (i + 1) % 21))
    edges.append((0, fc_base))  # left shoulder <-> face contour
    edges.append((1, fc_base))  # right shoulder <-> face contour

    A_root = torch.eye(N)
    adj = torch.zeros(N, N)
    for a, b in edges:
        adj[a, b] = 1.0
        adj[b, a] = 1.0

    dist = [-1] * N
    dist[0] = 0
    queue = [0]
    while queue:
        cur = queue.pop(0)
        for nb in range(N):
            if adj[cur, nb] > 0 and dist[nb] == -1:
                dist[nb] = dist[cur] + 1
                queue.append(nb)

    max_dist = max(d for d in dist if d >= 0)
    for i in range(N):
        if dist[i] == -1:
            dist[i] = max_dist + 1

    A_centripetal = torch.zeros(N, N)
    A_centrifugal = torch.zeros(N, N)

    for a, b in edges:
        for src, dst in [(a, b), (b, a)]:
            if dist[src] > dist[dst]:
                A_centripetal[src, dst] = 1.0
            elif dist[src] < dist[dst]:
                A_centrifugal[src, dst] = 1.0
            else:
                A_centripetal[src, dst] = 1.0
                A_centrifugal[src, dst] = 1.0

    A_centripetal = torch.clamp(A_centripetal + A_centripetal.T, max=1.0)
    A_centrifugal = torch.clamp(A_centrifugal + A_centrifugal.T, max=1.0)

    def sym_norm(A: torch.Tensor) -> torch.Tensor:
        deg = A.sum(dim=1)
        d_inv_sqrt = torch.where(deg > 0, deg.pow(-0.5), torch.zeros_like(deg))
        D_inv_sqrt = torch.diag(d_inv_sqrt)
        return D_inv_sqrt @ A @ D_inv_sqrt

    A_stack = torch.stack([
        sym_norm(A_root),
        sym_norm(A_centripetal),
        sym_norm(A_centrifugal),
    ], dim=0)

    return A_stack


class STGCNLayer(nn.Module):
    """A single Spatial-Temporal Graph Convolution layer."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        A: torch.Tensor,
        kernel_size_t: int = 9,
        stride_t: int = 1,
        residual: bool = True,
    ) -> None:
        super().__init__()
        K = A.shape[0]

        self.M = nn.Parameter(torch.ones(K, A.shape[1], A.shape[2]))
        self.register_buffer("A", A)

        self.spatial_conv = nn.Conv2d(in_channels, out_channels * K, kernel_size=1)

        pad_t = (kernel_size_t - 1) // 2
        self.temporal_conv = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=(kernel_size_t, 1),
                stride=(stride_t, 1),
                padding=(pad_t, 0),
            ),
            nn.BatchNorm2d(out_channels),
        )

        if not residual:
            self.residual_branch = lambda x: 0
        elif in_channels == out_channels and stride_t == 1:
            self.residual_branch = nn.Sequential(nn.BatchNorm2d(in_channels))
        else:
            self.residual_branch = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=(stride_t, 1)),
                nn.BatchNorm2d(out_channels),
            )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T, N = x.shape
        K = self.A.shape[0]

        res = self.residual_branch(x)

        x_sp = self.spatial_conv(x)
        x_sp = x_sp.view(B, K, -1, T, N)

        A_eff = self.A * self.M
        x_agg = torch.einsum("bkctv,kvn->bctn", x_sp, A_eff)

        out = self.temporal_conv(x_agg)
        out = out + res
        return self.relu(out)


class STGCN(nn.Module):
    """Spatial-Temporal Graph Convolutional Network for skeleton-based ISLR."""

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        in_channels: int = SKEL_C_IN,
        num_joints: int = N_KEYPOINTS,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()

        A = _build_adjacency_matrix()
        self.data_bn = nn.BatchNorm1d(in_channels * num_joints)

        layer_cfg = [
            (in_channels, 64, 9, 1),
            (64, 64, 9, 1),
            (64, 64, 9, 1),
            (64, 128, 9, 2),
            (128, 128, 9, 1),
            (128, 128, 9, 1),
            (128, 256, 9, 2),
            (256, 256, 9, 1),
            (256, 256, 9, 1),
        ]

        self.layers = nn.ModuleList()
        for idx, (c_in, c_out, kt, st) in enumerate(layer_cfg):
            self.layers.append(
                STGCNLayer(
                    in_channels=c_in,
                    out_channels=c_out,
                    A=A,
                    kernel_size_t=kt,
                    stride_t=st,
                    residual=(idx != 0),
                )
            )

        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(256, num_classes)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T, N = x.shape

        x = x.permute(0, 3, 1, 2).contiguous()
        x = x.view(B, N * C, T)
        x = self.data_bn(x)
        x = x.view(B, N, C, T).permute(0, 2, 3, 1)

        for layer in self.layers:
            x = layer(x)

        x = x.mean(dim=[2, 3])
        x = self.dropout(x)
        return self.head(x)


MODEL_REGISTRY = {
    "r3d18": build_r3d18,
    "swin_t": build_video_swin_t,
    "stgcn": lambda **kw: STGCN(**kw),
}


def get_model(name: str, num_classes: int = NUM_CLASSES, **kwargs) -> nn.Module:
    """Instantiates a model by name from the MODEL_REGISTRY."""
    name = name.lower()
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](num_classes=num_classes, **kwargs)


if __name__ == "__main__":
    print("models.py - shape smoke test")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stgcn = get_model("stgcn").to(device)
    dummy_skel = torch.randn(2, 3, 64, 75, device=device)
    out = stgcn(dummy_skel)
    assert out.shape == (2, NUM_CLASSES)
    print(f"  ST-GCN    : input {tuple(dummy_skel.shape)} -> output {tuple(out.shape)}  OK")

    try:
        r3d = get_model("r3d18", pretrained=False).to(device)
        dummy_rgb = torch.randn(2, 3, 32, 112, 112, device=device)
        out = r3d(dummy_rgb)
        assert out.shape == (2, NUM_CLASSES)
        print(f"  R3D-18    : input {tuple(dummy_rgb.shape)} -> output {tuple(out.shape)}  OK")
    except ImportError as e:
        print(f"  R3D-18 skipped: {e}")
