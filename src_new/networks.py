import torch
import matplotlib.pyplot as plt
import numpy as np
from src_new.utils import bmtm, bmtv, bmmt, bbmv
from src_new.lie_algebra import SO3
import torch.nn.functional as F

class BaseNet(torch.nn.Module):
    def __init__(self, in_dim, out_dim, c0, dropout, ks, ds, momentum):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        # channel dimension
        c1 = 2*c0
        c2 = 2*c1
        c3 = 2*c2
        # kernel dimension (odd number)
        k0 = ks[0]
        k1 = ks[1]
        k2 = ks[2]
        k3 = ks[3]
        # dilation dimension
        d0 = ds[0]
        d1 = ds[1]
        d2 = ds[2]
        # padding
        p0 = (k0-1) + d0*(k1-1) + d0*d1*(k2-1) + d0*d1*d2*(k3-1)
        # nets
        self.cnn = torch.nn.Sequential(
            torch.nn.ReplicationPad1d((p0, 0)), # padding at start
            torch.nn.Conv1d(in_dim, c0, k0, dilation=1),
            torch.nn.BatchNorm1d(c0, momentum=momentum),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Conv1d(c0, c1, k1, dilation=d0),
            torch.nn.BatchNorm1d(c1, momentum=momentum),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Conv1d(c1, c2, k2, dilation=d0*d1),
            torch.nn.BatchNorm1d(c2, momentum=momentum),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Conv1d(c2, c3, k3, dilation=d0*d1*d2),
            torch.nn.BatchNorm1d(c3, momentum=momentum),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Conv1d(c3, out_dim, 1, dilation=1),
            torch.nn.ReplicationPad1d((0, 0)), # no padding at end
        )
        # for normalizing inputs
        self.mean_u = torch.nn.Parameter(torch.zeros(in_dim),
            requires_grad=False)
        self.std_u = torch.nn.Parameter(torch.ones(in_dim),
            requires_grad=False)

    def forward(self, us):
        u = self.norm(us).transpose(1, 2)
        y = self.cnn(u)
        return y

    def norm(self, us):
        return (us-self.mean_u)/self.std_u

    def set_normalized_factors(self, mean_u, std_u):
        self.mean_u = torch.nn.Parameter(mean_u.cuda(), requires_grad=False)
        self.std_u = torch.nn.Parameter(std_u.cuda(), requires_grad=False)


class GyroNet(BaseNet):
    def __init__(self, in_dim, out_dim, c0, dropout, ks, ds, momentum,
        gyro_std):
        super().__init__(in_dim, out_dim, c0, dropout, ks, ds, momentum)
        gyro_std = torch.Tensor(gyro_std)
        self.gyro_std = torch.nn.Parameter(gyro_std, requires_grad=False)

        gyro_Rot = 0.05*torch.randn(3, 3).cuda()
        self.gyro_Rot = torch.nn.Parameter(gyro_Rot)
        self.Id3 = torch.eye(3).cuda()

    def forward(self, us):
        ys = super().forward(us)
        Rots = (self.Id3 + self.gyro_Rot).expand(us.shape[0], us.shape[1], 3, 3)
        Rot_us = bbmv(Rots, us[:, :, :3])
        return self.gyro_std*ys.transpose(1, 2) + Rot_us

# ---------------------------------------------------------------------------
# TCN-based gyro model
# ---------------------------------------------------------------------------

class TemporalBlock(torch.nn.Module):
    """
    Standard TCN residual block.
    Input:  (B, C_in, T)
    Output: (B, C_out, T)
    """
    def __init__(self, in_channels, out_channels,
                 kernel_size=3, dilation=1,
                 dropout=0.1, momentum=0.1, causal=False):
        super().__init__()
        self.causal = causal

        padding = (kernel_size - 1) * dilation
        if causal:
            # pad only on the left (for online use)
            self.pad = (padding, 0)
        else:
            # "same" padding (approximate) for offline denoising
            self.pad = (padding // 2, padding - padding // 2)

        # first conv
        self.conv1 = torch.nn.Conv1d(in_channels, out_channels,
                                     kernel_size, dilation=dilation)
        self.bn1 = torch.nn.BatchNorm1d(out_channels, momentum=momentum)

        # second conv
        self.conv2 = torch.nn.Conv1d(out_channels, out_channels,
                                     kernel_size, dilation=dilation)
        self.bn2 = torch.nn.BatchNorm1d(out_channels, momentum=momentum)

        self.dropout = torch.nn.Dropout(dropout)

        # residual projection if channels differ
        if in_channels != out_channels:
            self.res_conv = torch.nn.Conv1d(in_channels, out_channels,
                                            kernel_size=1)
        else:
            self.res_conv = None

    def forward(self, x):
        # x: (B, C_in, T)
    
        x_padded = F.pad(x, self.pad)

        y = self.conv1(x_padded)
        y = self.bn1(y)
        y = F.gelu(y)
        y = self.dropout(y)

        y = F.pad(y, self.pad)
        y = self.conv2(y)
        y = self.bn2(y)
        y = F.gelu(y)
        y = self.dropout(y)

        if self.res_conv is not None:
            res = self.res_conv(x)
        else:
            res = x

        out = F.gelu(y + res)
        return out


class TCNBackbone(torch.nn.Module):
    """
    Multi-layer TCN over IMU sequence.
    Input:  (B, T, in_dim)
    Output: (B, T, out_dim)
    """
    def __init__(self, in_dim, out_dim, num_levels,
                 c0=32, kernel_size=3, dropout=0.1,
                 momentum=0.1, causal=False):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        # Build channel sizes for each level
        channels = []
        c_in = in_dim
        for level in range(num_levels):
            c_out = c0 * (2 ** level)   # 16, 32, 64, ...
            channels.append((c_in, c_out))
            c_in = c_out

        blocks = []
        for level, (c_in, c_out) in enumerate(channels):
            dilation = 2 ** level       # 1, 2, 4, 8, ...
            blocks.append(
                TemporalBlock(c_in, c_out,
                              kernel_size=kernel_size,
                              dilation=dilation,
                              dropout=dropout,
                              momentum=momentum,
                              causal=causal)
            )

        self.tcn = torch.nn.ModuleList(blocks)
        self.head = torch.nn.Conv1d(channels[-1][1], out_dim, kernel_size=1)

        # for normalizing inputs (same idea as BaseNet)
        self.mean_u = torch.nn.Parameter(torch.zeros(in_dim),
                                         requires_grad=False)
        self.std_u  = torch.nn.Parameter(torch.ones(in_dim),
                                         requires_grad=False)

    def set_normalized_factors(self, mean_u, std_u):
        # called from learning.py after .cuda()
        device = self.mean_u.device
        self.mean_u = torch.nn.Parameter(mean_u.to(device), requires_grad=False)
        self.std_u  = torch.nn.Parameter(std_u.to(device),  requires_grad=False)

    def norm(self, us):
        # us: (B, T, in_dim)
        return (us - self.mean_u) / self.std_u

    def forward(self, us):
        """
        us: (B, T, in_dim)
        returns: (B, T, out_dim)
        """
        x = self.norm(us).transpose(1, 2)  # (B, in_dim, T)
        for block in self.tcn:
            x = block(x)                  # (B, C_l, T)
        x = self.head(x)                  # (B, out_dim, T)
        return x.transpose(1, 2)          # (B, T, out_dim)


class GyroTCN(torch.nn.Module):
    """
    Gyroscope error-compensation model using a TCN backbone.
    Drop-in replacement for GyroNet: same constructor signature and forward.
    """
    def __init__(self, in_dim, out_dim, c0, dropout, ks, ds, momentum,
                 gyro_std, num_levels=4, causal=False):
        super().__init__()

        # We just use ks[0] as the TCN kernel size
        k = ks[0] if len(ks) > 0 else 3

        self.backbone = TCNBackbone(
            in_dim=in_dim,
            out_dim=out_dim,
            num_levels=num_levels,
            c0=c0,
            kernel_size=k,
            dropout=dropout,
            momentum=momentum,
            causal=causal
        )

        gyro_std = torch.Tensor(gyro_std)
        self.gyro_std = torch.nn.Parameter(gyro_std, requires_grad=False)

        gyro_Rot = 0.05 * torch.randn(3, 3)
        self.gyro_Rot = torch.nn.Parameter(gyro_Rot)

        # 3x3 identity as buffer (will move with .cuda())
        self.register_buffer("Id3", torch.eye(3))

    def set_normalized_factors(self, mean_u, std_u):
        self.backbone.set_normalized_factors(mean_u, std_u)

    def forward(self, us):
        """
        us: (B, T, 6)
        returns: (B, T, 3)  -- denoised gyro (same as GyroNet)
        """
        # TCN predicts gyro error or correction
        delta_omega = self.backbone(us)         # (B, T, 3)

        # linear gyro model (like original GyroNet)
        gyro_raw = us[:, :, :3]                # (B, T, 3)
        B, T, _ = gyro_raw.shape
        Rots = (self.Id3 + self.gyro_Rot).expand(B, T, 3, 3)
        Rot_us = bbmv(Rots, gyro_raw)          # (B, T, 3)

        return Rot_us + self.gyro_std * delta_omega


#############################################
# TCN + Channel Attention for Gyro Denoising
#############################################

class ChannelAttention1D(torch.nn.Module):
    """
    SE-style channel attention for 1D feature maps.

    Input:  x (B, C, T)
    Output: same shape, channels reweighted by data-dependent gates.

    - If causal=False: global average over full sequence (offline).
    - If causal=True: running average over past samples only (online/causal),
      with a different gate at each time step.
    """
    def __init__(self, channels, reduction=8, causal=False):
        super().__init__()
        self.causal = causal
        self.channels = channels
        hidden = max(channels // reduction, 4)
        self.fc1 = torch.nn.Linear(channels, hidden)
        self.fc2 = torch.nn.Linear(hidden, channels)

    def forward(self, x):
        # x: (B, C, T)
        B, C, T = x.shape
        assert C == self.channels, f"Expected {self.channels} channels, got {C}"

        if not self.causal:
            # ---- OFFLINE / NON-CAUSAL: global avg over entire T ----
            # s: (B, C)
            s = x.mean(dim=2)

            h = F.relu(self.fc1(s))        # (B, hidden)
            z = self.fc2(h)                # (B, C)
            w = torch.sigmoid(z)           # (B, C)

            # broadcast over time: (B, C, 1) -> (B, C, T)
            w = w.unsqueeze(-1)
            return x * w

        else:
            # ---- ONLINE / CAUSAL: running average over past only ----
            # running mean per channel over time:
            # s_run[b, c, t] = mean_{τ=0..t} x[b, c, τ]
            cumsum = x.cumsum(dim=2)                # (B, C, T)
            idx = torch.arange(1, T + 1, device=x.device, dtype=x.dtype)
            idx = idx.view(1, 1, T)                 # (1, 1, T)
            s_run = cumsum / idx                    # (B, C, T)

            # We now have a summary vector per (batch, time): s_t ∈ ℝ^C
            # Flatten time and batch to feed through the MLP.
            s_flat = s_run.permute(0, 2, 1).reshape(B * T, C)  # (B*T, C)

            h_flat = F.relu(self.fc1(s_flat))       # (B*T, hidden)
            z_flat = self.fc2(h_flat)               # (B*T, C)
            w_flat = torch.sigmoid(z_flat)          # (B*T, C)

            # Reshape back to (B, C, T)
            w = w_flat.view(B, T, C).permute(0, 2, 1)  # (B, C, T)

            return x * w

# class ChannelAttention1D(torch.nn.Module):
#     """
#     Simple SE-style channel attention for 1D feature maps.

#     Input:  x (B, C, T)
#     Output: same shape, channels reweighted by data-dependent gates.
#     """
#     def __init__(self, channels, reduction=8):
#         super().__init__()
#         hidden = max(channels // reduction, 4)
#         self.fc1 = torch.nn.Linear(channels, hidden)
#         self.fc2 = torch.nn.Linear(hidden, channels)

#     def forward(self, x):
#         # x: (B, C, T)
#         B, C, T = x.shape

#         # Global average pooling over time
#         s = x.mean(dim=2)             # (B, C)

#         # MLP: C -> C/reduction -> C
#         h = F.relu(self.fc1(s))       # (B, hidden)
#         z = self.fc2(h)               # (B, C)

#         # Channel gates
#         w = torch.sigmoid(z).unsqueeze(-1)  # (B, C, 1)

#         return x * w

# class ChannelAttention1D(torch.nn.Module):
#     """
#     Channel attention for 1D feature maps using BOTH global average
#     and max pooling over time (CBAM-style).

#     Input:  x (B, C, T)
#     Output: same shape, channels reweighted by data-dependent gates.
#     """
#     def __init__(self, channels, reduction=8):
#         super().__init__()
#         hidden = max(channels // reduction, 4)
#         # shared MLP for avg and max descriptors
#         self.fc1 = torch.nn.Linear(channels, hidden)
#         self.fc2 = torch.nn.Linear(hidden, channels)

#     def forward(self, x):
#         # x: (B, C, T)
#         B, C, T = x.shape

#         # ---- global pooling over time ----
#         # average pooling: overall energy of each channel
#         avg_pool = x.mean(dim=2)          # (B, C)

#         # max pooling: strongest activation of each channel
#         max_pool, _ = x.max(dim=2)        # (B, C)

#         # ---- shared MLP for both descriptors ----
#         # avg path
#         h_avg = F.relu(self.fc1(avg_pool))    # (B, hidden)
#         z_avg = self.fc2(h_avg)               # (B, C)

#         # max path
#         h_max = F.relu(self.fc1(max_pool))    # (B, hidden)
#         z_max = self.fc2(h_max)               # (B, C)

#         # combine and squash to gates
#         z = z_avg + z_max                     # (B, C)
#         w = torch.sigmoid(z).unsqueeze(-1)    # (B, C, 1)

#         # reweight channels (same gate for all time steps)
#         return x * w

class TemporalBlock(torch.nn.Module):
    """
    Standard TCN residual block.
    Input:  (B, C_in, T)
    Output: (B, C_out, T)
    """
    def __init__(self, in_channels, out_channels,
                 kernel_size=3, dilation=1,
                 dropout=0.1, momentum=0.1, causal=False):
        super().__init__()
        self.causal = causal

        padding = (kernel_size - 1) * dilation
        if causal:
            # causal: pad only on the left (no future info)
            self.pad = (padding, 0)
        else:
            # non-causal: approx "same" padding (past + future)
            self.pad = (padding // 2, padding - padding // 2)

        # first conv
        self.conv1 = torch.nn.Conv1d(in_channels, out_channels,
                               kernel_size, dilation=dilation)
        self.bn1 = torch.nn.BatchNorm1d(out_channels, momentum=momentum)

        # second conv
        self.conv2 = torch.nn.Conv1d(out_channels, out_channels,
                               kernel_size, dilation=dilation)
        self.bn2 = torch.nn.BatchNorm1d(out_channels, momentum=momentum)

        self.dropout = torch.nn.Dropout(dropout)

        # residual projection if channels differ
        if in_channels != out_channels:
            self.res_conv = torch.nn.Conv1d(in_channels, out_channels, kernel_size=1)
        else:
            self.res_conv = None

    def forward(self, x):
        # x: (B, C_in, T)
        x_padded = F.pad(x, self.pad)

        y = self.conv1(x_padded)
        y = self.bn1(y)
        y = F.gelu(y)
        y = self.dropout(y)

        y = F.pad(y, self.pad)
        y = self.conv2(y)
        y = self.bn2(y)
        y = F.gelu(y)
        y = self.dropout(y)

        if self.res_conv is not None:
            res = self.res_conv(x)
        else:
            res = x

        out = F.gelu(y + res)
        return out


class TCNBackboneAttn(torch.nn.Module):
    """
    Multi-layer TCN over IMU sequence with channel attention on top of each block.

    Input:  (B, T, in_dim)
    Output: (B, T, out_dim)
    """
    def __init__(self, in_dim, out_dim, num_levels,
                 c0=32, kernel_size=3, dropout=0.1,
                 momentum=0.1, causal=False, attn_reduction=8):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim

        # Build channel sizes for each level
        channels = []
        c_in = in_dim
        for level in range(num_levels):
            c_out = c0 * (2 ** level)   # 16, 32, 64, ...
            channels.append((c_in, c_out))
            c_in = c_out

        # Build TCN blocks and attention modules
        self.blocks = torch.nn.ModuleList()
        self.attn   = torch.nn.ModuleList()
        for level, (c_in, c_out) in enumerate(channels):
            dilation = 2 ** level       # 1, 2, 4, 8, ...
            self.blocks.append(
                TemporalBlock(c_in, c_out,
                              kernel_size=kernel_size,
                              dilation=dilation,
                              dropout=dropout,
                              momentum=momentum,
                              causal=causal)
            )
            # self.attn.append(
            #     ChannelAttention1D(c_out, reduction=attn_reduction)
            # )
            self.attn.append(
        ChannelAttention1D(c_out,
                           reduction=attn_reduction,
                           causal=causal)
            )

           

        # Final head: map last C_out -> out_dim (e.g., 3 gyro channels)
        self.head = torch.nn.Conv1d(channels[-1][1], out_dim, kernel_size=1)

        # for normalizing inputs (same idea as BaseNet)
        self.mean_u = torch.nn.Parameter(torch.zeros(in_dim),
                                   requires_grad=False)
        self.std_u  = torch.nn.Parameter(torch.ones(in_dim),
                                   requires_grad=False)

    def set_normalized_factors(self, mean_u, std_u):
        # called from learning.py after .cuda()
        device = self.mean_u.device
        self.mean_u = torch.nn.Parameter(mean_u.to(device), requires_grad=False)
        self.std_u  = torch.nn.Parameter(std_u.to(device),  requires_grad=False)

    def norm(self, us):
        # us: (B, T, in_dim)
        return (us - self.mean_u) / self.std_u

    def forward(self, us):
        """
        us: (B, T, in_dim)
        returns: (B, T, out_dim)
        """
        x = self.norm(us).transpose(1, 2)  # (B, in_dim, T)

        # TCN blocks + attention after each
        for block, attn in zip(self.blocks, self.attn):
            x = block(x)                  # (B, C_l, T)
            x = attn(x)                   # channel-wise reweighting

        x = self.head(x)                  # (B, out_dim, T)
        return x.transpose(1, 2)          # (B, T, out_dim)


class GyroTCNAttn(torch.nn.Module):
    """
    Gyroscope error-compensation model using a TCN backbone with channel attention.
    Drop-in replacement for GyroNet / GyroTCN.

    Constructor matches (in_dim, out_dim, c0, dropout, ks, ds, momentum, gyro_std, ...)
    so you can plug it into your existing learning.py code.
    """
    def __init__(self, in_dim, out_dim, c0, dropout, ks, ds, momentum,
                 gyro_std, num_levels=4, causal=False, attn_reduction=8):
        super().__init__()

        # We just use ks[0] as the TCN kernel size
        k = ks[0] if len(ks) > 0 else 3

        self.backbone = TCNBackboneAttn(
            in_dim=in_dim,
            out_dim=out_dim,
            num_levels=num_levels,
            c0=c0,
            kernel_size=k,
            dropout=dropout,
            momentum=momentum,
            causal=causal,
            attn_reduction=attn_reduction,
        )

        gyro_std = torch.Tensor(gyro_std)
        self.gyro_std = torch.nn.Parameter(gyro_std, requires_grad=False)

        gyro_Rot = 0.05 * torch.randn(3, 3)
        self.gyro_Rot = torch.nn.Parameter(gyro_Rot)

        # 3x3 identity as buffer (will move with .cuda())
        self.register_buffer("Id3", torch.eye(3))

    def set_normalized_factors(self, mean_u, std_u):
        self.backbone.set_normalized_factors(mean_u, std_u)

    def forward(self, us):
        """
        us: (B, T, 6)
        returns: (B, T, 3)  -- denoised gyro (same as GyroNet / GyroTCN)
        """
        # TCN+Attention predicts gyro error or correction
        delta_omega = self.backbone(us)         # (B, T, 3)

        # linear gyro model (like original GyroNet)
        gyro_raw = us[:, :, :3]                # (B, T, 3)
        B, T, _ = gyro_raw.shape
        Rots = (self.Id3 + self.gyro_Rot).expand(B, T, 3, 3)
        Rot_us = bbmv(Rots, gyro_raw)          # (B, T, 3)

        return Rot_us + self.gyro_std * delta_omega
