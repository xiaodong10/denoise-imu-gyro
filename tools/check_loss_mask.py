#!/usr/bin/env python3
"""Check loss-produced mask vs base mask and plot with GT and raw IMU.

Usage: run from repository root
python tools/check_loss_mask.py

Produces plots under results/TUM/<seq>_loss_mask_check.png and prints simple stats.
"""
import os
import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt
import sys
# ensure repository root is on sys.path so `from src...` works when running the script
# compute repo root (two levels up from this file) and insert it at front of sys.path
_repo_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from src.losses import GyroLoss
from src.lie_algebra import SO3

base_dir = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
predata_dir = os.path.join(base_dir, 'data/TUM')
results_dir = os.path.join(base_dir, 'results/TUM')

# sequences to check
seqs = ['dataset-room2', 'dataset-room4']

# Loss parameters (match training settings)
min_train_freq = 16
max_train_freq = 32
min_N = int(np.log2(min_train_freq))
max_N = int(np.log2(max_train_freq))
dt = 0.005
w = 1e6
huber = 0.005

# device
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

loss_mod = GyroLoss(w=w, min_N=min_N, max_N=max_N, dt=dt, target='quaternion mask', huber=huber)
# try moving weight if created on cuda but environment differs
try:
    loss_mod.weight = loss_mod.weight.to(device)
except Exception:
    pass

for seq in seqs:
    p_us = os.path.join(predata_dir, f"{seq}.p")
    p_gt = os.path.join(predata_dir, f"{seq}_gt.p")
    if not os.path.exists(p_us) or not os.path.exists(p_gt):
        print(f"Missing predata for {seq}, skipping")
        continue

    with open(p_us, 'rb') as f:
        d_us = pickle.load(f)
    with open(p_gt, 'rb') as f:
        d_gt = pickle.load(f)

    us = np.array(d_us['us'])  # (T,6)
    xs = np.array(d_us['xs'])  # (T-j0,4) base-hop
    qs = np.array(d_gt['qs'])  # (T,4) quats

    # base per-step mask from xs (same as per_step_mask_from_base paints intervals)
    j0 = min_train_freq
    T = len(us)
    base = (xs[:,3] > 0.5).astype(int)
    m = np.zeros(T+1, dtype=int)
    idx = np.where(base == 1)[0]
    if idx.size:
        for i in idx:
            m[i:i+j0+1] += 1
    perstep_mask = (np.cumsum(m)[:T] > 0).astype(int)

    # prepare inputs for loss: shape (N, L, 4) and hat_xs (N, L, 3)
    # we'll use single batch N=1 with full-length sequences.
    xs_in = torch.as_tensor(xs[np.newaxis, ...], dtype=torch.float32, device=device)

    # Need hat_xs: predicted gyro. The loss expects hat_xs aligned with xs hops
    # xs has length T - j0 (base-hop). Use raw gyro samples starting at j0 so lengths match.
    hat_src = us[j0:j0 + xs.shape[0], :3]
    if hat_src.shape[0] != xs.shape[0]:
        # fallback: trim or pad as needed
        L = xs.shape[0]
        hat_src = hat_src[:L]
        if hat_src.shape[0] < L:
            pad = np.zeros((L - hat_src.shape[0], 3), dtype=hat_src.dtype)
            hat_src = np.vstack([hat_src, pad])
    hat_xs = torch.as_tensor(hat_src[np.newaxis, ...], dtype=torch.float32, device=device)

    # call loss forward to get mask
    # ensure sequence length is divisible by 2**min_N (required by decimation in loss)
    L = xs_in.shape[1]
    base_div = 2 ** min_N
    L_aligned = (L // base_div) * base_div
    if L_aligned != L:
        print(f"Trimming sequence from {L} to {L_aligned} (align to {base_div}) to avoid decimation shape mismatch")
        xs_in = xs_in[:, :L_aligned, :]
        hat_xs = hat_xs[:, :L_aligned, :]

    print(f"Calling loss with xs_in.shape={tuple(xs_in.shape)}, hat_xs.shape={tuple(hat_xs.shape)}")
    try:
        loss_val, masks = loss_mod.forward_with_quaternion_mask(xs_in, hat_xs, return_mask=True)
    except TypeError:
        # older signature (return_mask not supported) - call without return
        res = loss_mod.forward_with_quaternion_mask(xs_in, hat_xs)
        # masks not returned
        masks = None
        loss_val = res
    except Exception as e:
        # print exception and re-raise for debugging
        print(f"Loss forward raised: {e.__class__.__name__}: {e}")
        raise

    # masks shape: (N, L'), squeeze batch
    if masks is None:
        print(f"Loss produced no mask for {seq}")
        loss_mask = None
    else:
        loss_mask = masks.squeeze(0).cpu().numpy()  # shape L'

    # For plotting, align lengths. The mask corresponds to hops at decimated rate; but here masks should align with per-step mask length after the conv logic.
    # We'll plot perstep_mask (T,) and loss_mask repeated/upsampled if needed or trimmed.

    # Convert gt quaternions to Euler for plotting
    def rottraj_from_quats(qs_np):
        qs_t = torch.as_tensor(qs_np, device=device, dtype=torch.double)
        qs_t = SO3.qnorm(qs_t)
        R = SO3.from_quaternion(qs_t, ordering='wxyz').cpu().numpy()
        return R

    R_gt = rottraj_from_quats(qs)
    # compute euler (deg)
    roll = np.arctan2(R_gt[:,2,1], R_gt[:,2,2]) * 180.0/np.pi
    pitch = np.arctan2(-R_gt[:,2,0], np.sqrt(R_gt[:,2,1]**2 + R_gt[:,2,2]**2)) * 180.0/np.pi
    yaw = np.arctan2(R_gt[:,1,0], R_gt[:,0,0]) * 180.0/np.pi

    time = np.arange(len(roll))

    fig, axs = plt.subplots(4,1, figsize=(14,8), sharex=True)
    axs[0].plot(time, roll, label='roll (deg)')
    axs[0].legend()
    axs[1].plot(time, pitch, label='pitch (deg)')
    axs[1].legend()
    axs[2].plot(time, yaw, label='yaw (deg)')
    axs[2].legend()

    # raw gyro magnitude
    gyro_mag = np.linalg.norm(us[:,:3], axis=1)
    axs[3].plot(time, gyro_mag, label='raw gyro |w| (rad/s)')
    axs[3].legend()

    # plot base per-step mask as red stems where invalid (0)
    inv_idx = np.where(perstep_mask == 0)[0]
    axs[0].vlines(inv_idx, ymin=min(roll)-5, ymax=max(roll)+5, color='red', alpha=0.4, linewidth=1, label='base invalid')
    axs[1].vlines(inv_idx, ymin=min(pitch)-5, ymax=max(pitch)+5, color='red', alpha=0.4)
    axs[2].vlines(inv_idx, ymin=min(yaw)-20, ymax=max(yaw)+20, color='red', alpha=0.4)
    axs[3].vlines(inv_idx, ymin=min(gyro_mag)-0.1, ymax=max(gyro_mag)+0.1, color='red', alpha=0.4)

    # plot loss mask if present: mask==0 invalid -> show gray bands
    if loss_mask is not None:
        # loss_mask may be shorter; try to align by simple trimming or repeat
        Lm = len(loss_mask)
        if Lm == len(time):
            loss_mask_aligned = loss_mask
        else:
            # upsample by nearest-neighbor to match time length
            loss_mask_aligned = np.repeat(loss_mask, int(np.ceil(len(time)/Lm)))[:len(time)]
    mask_bool = (loss_mask_aligned == 0)
    # Shade invalid regions with pink, translucent fill so the GT trace remains visible
    # roll
    y0r, y1r = min(roll) - 5, max(roll) + 5
    axs[0].fill_between(time, y0r, y1r, where=mask_bool, facecolor='#ff69b4', alpha=0.2, interpolate=True, label='loss invalid')
    # pitch
    y0p, y1p = min(pitch) - 5, max(pitch) + 5
    axs[1].fill_between(time, y0p, y1p, where=mask_bool, facecolor='#ff69b4', alpha=0.2, interpolate=True)
    # yaw (wider band)
    y0y, y1y = min(yaw) - 20, max(yaw) + 20
    axs[2].fill_between(time, y0y, y1y, where=mask_bool, facecolor='#ff69b4', alpha=0.2, interpolate=True)
    # gyro magnitude
    y0g, y1g = min(gyro_mag) - 0.1, max(gyro_mag) + 0.1
    axs[3].fill_between(time, y0g, y1g, where=mask_bool, facecolor='#ff69b4', alpha=0.2, interpolate=True)
    inv_loss_idx = np.where(loss_mask_aligned == 0)[0]

    for ax in axs:
        ax.grid(True)

    plt.suptitle(f"Loss mask check: {seq}")
    out_path = os.path.join(results_dir, f"{seq}_loss_mask_check.png")
    os.makedirs(results_dir, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)

    # print simple stats
    print(f"{seq}: perstep invalid count={int((perstep_mask==0).sum())}, loss_mask invalid (after align)={(inv_loss_idx.size if loss_mask is not None else 'N/A')}\nSaved plot {out_path}")

print('Done')
