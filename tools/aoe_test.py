import os
import torch
import numpy as np
import src.learning as lr
import src.networks as sn
import src.losses as sl
import src.dataset as ds

# Define base directory
base_dir = os.path.dirname(os.path.realpath(__file__))
data_dir = os.path.join(base_dir, '../data/TUM')

# Define dataset parameters
dataset_params = {
    'data_dir': data_dir,
    'predata_dir': os.path.join(base_dir, '../data/TUM'),
    'train_seqs': [
        'dataset-room1',
        'dataset-room3',
        'dataset-room5',
    ],
    'val_seqs': [
        'dataset-room2',
        'dataset-room4',
        'dataset-room6',
    ],
    'test_seqs': [
        'dataset-room2',
        'dataset-room4',
        'dataset-room6',
    ],
    'N': 32 * 500,
    'min_train_freq': 16,
    'max_train_freq': 32,
}

# Define training parameters
train_params = {
    'optimizer_class': torch.optim.Adam,
    'optimizer': {
        'lr': 0.01,
        'weight_decay': 1e-1,
        'amsgrad': False,
    },
    'loss_class': sl.GyroLoss,
    'loss': {
        'dt': 0.005,
    },
    'n_epochs': 1800,
    'freq_val': 600,
    'res_dir': os.path.join(base_dir, '../results/TUM'),
    'tb_dir': os.path.join(base_dir, '../results/runs/TUM'),
}

# Define dataset class
dataset_class = ds.TUMVIDataset

# Initialize learning process
learning_process = lr.LearningBasedProcessing(
    res_dir=train_params['res_dir'],
    tb_dir=train_params['tb_dir'],
    net_class=sn.GyroNet,
    net_params={
        'in_dim': 6,
        'out_dim': 3,
        'c0': 16,
        'dropout': 0.1,
        'ks': [7, 7, 7, 7],
        'ds': [4, 4, 4],
        'momentum': 0.1,
        'gyro_std': [0.2 * np.pi / 180, 0.2 * np.pi / 180, 0.2 * np.pi / 180],
    },
    address=None,
    dt=train_params['loss']['dt']
)

# ===== AOE computation (paste right after test(...)) =====
from src.lie_algebra import SO3
import math
import matplotlib.pyplot as plt

device = torch.device('cuda:0')  # pick your GPU
dtype  = torch.double            # SO3 code expects double

# If your SO3 class has a cached identity (common), force it onto GPU:
try:
    SO3.Id = torch.eye(3, dtype=dtype, device=device)
except Exception:
    pass  # if SO3.Id doesn't exist, no worries
def rottraj_from_quats(qs_np):
    qs = torch.as_tensor(qs_np, device=device, dtype=dtype)
    qs = SO3.qnorm(qs)
    R  = SO3.from_quaternion(qs, ordering='wxyz')        # (T,3,3) on GPU
    return R

def integrate_rates_to_quats(omega, dt, q0):
    """
    omega: (T,3) rad/s (np or tensor)
    q0   : (4,)  unit quat wxyz (np or tensor)
    returns: (T+1,3,3) rotation matrices on GPU
    """
    # (1) axis-angle increments on GPU
    phi = torch.as_tensor(omega, device=device, dtype=dtype) * dt  # (T,3)

    # (2) exp map to incremental rotations
    dR = SO3.exp(phi)                                              # (T,3,3) GPU

    # (3) initial rotation R0 from q0 (add batch dim!)
    q0b = torch.as_tensor(q0, device=device, dtype=dtype).unsqueeze(0)  # (1,4)
    q0b = SO3.qnorm(q0b)                                                # (1,4)
    R0  = SO3.from_quaternion(q0b, ordering='wxyz')[0]                  # (3,3)

    # (4) left-multiply increments (body rates)
    T = phi.shape[0]
    R = torch.empty((T+1, 3, 3), dtype=dtype, device=device)
    R[0] = R0
    for t in range(T):
        R[t+1] = R[t] @ dR[t]
    return R

def aoe_from_rotmats(R_gt, R_est, mask=None):
    # Align initial frame
    align = R_gt[0] @ R_est[0].transpose(0,1)
    R_est = torch.einsum('ij,tjk->tik', align, R_est)

    R_err = torch.einsum('tij,tjk->tik', R_gt.transpose(1,2), R_est)  # GPU
    xi    = SO3.log(R_err)                                            # (T,3)
    if mask is not None:
        m = torch.as_tensor(mask, device=device, dtype=torch.bool)
        xi = xi[m]
    aoe_rad = torch.sqrt((xi**2).sum(dim=1).mean())
    return float((aoe_rad * 180.0 / np.pi).item())

def per_step_mask_from_base(xs, T, j0, device):
    """
    xs: (T-j0, 4) with xs[:,3] = base-hop mask in {0,1} for hops [k -> k+j0]
    T : total IMU steps (len(us))
    j0: min_train_freq used when building xs
    returns: m (T,) bool per-step mask on `device`
    """
    base = torch.as_tensor(xs[:, 3] > 0.5, device=device)  # (T-j0,)
    m = torch.zeros(T + 1, dtype=torch.int32, device=device)

    # paint each valid hop interval [k, k+j0] using a difference array
    idx = torch.nonzero(base, as_tuple=False).flatten()
    if idx.numel():
        one = torch.ones_like(idx, dtype=torch.int32, device=device)
        m.index_add_(0, idx,         one)
        m.index_add_(0, idx + j0 + 1, -one)

    m = torch.cumsum(m, dim=0)[:T] > 0                      # (T,) True if covered
    return m

def save_rotation_matrices_with_mask(R_gt, R_raw, R_net, m, seq_name, output_dir):
    """
    Saves a plot of rotation matrices (R_gt, R_raw, R_net) with the mask (m) as a figure.

    Args:
        R_gt (torch.Tensor): Ground truth rotation matrices (T, 3, 3).
        R_raw (torch.Tensor): Rotation matrices from raw gyro (T, 3, 3).
        R_net (torch.Tensor): Rotation matrices from predicted gyro (T, 3, 3).
        m (torch.Tensor): Mask indicating valid/invalid timestamps (T,).
        seq_name (str): Name of the sequence for labeling the plot.
        output_dir (str): Directory to save the figure.
    """
    # Convert rotation matrices to Euler angles (roll, pitch, yaw)
    def rotation_to_euler(R):
        roll = torch.atan2(R[:, 2, 1], R[:, 2, 2])
        pitch = torch.atan2(-R[:, 2, 0], torch.sqrt(R[:, 2, 1]**2 + R[:, 2, 2]**2))
        yaw = torch.atan2(R[:, 1, 0], R[:, 0, 0])
        return roll.cpu().numpy(), pitch.cpu().numpy(), yaw.cpu().numpy()

    roll_gt, pitch_gt, yaw_gt = rotation_to_euler(R_gt)
    roll_raw, pitch_raw, yaw_raw = rotation_to_euler(R_raw)
    roll_net, pitch_net, yaw_net = rotation_to_euler(R_net)

    # Convert radians to degrees for easier human interpretation
    conv = 180.0 / np.pi

    # Align angles to GT initial value and unwrap yaw relative to GT to avoid wrap jumps
    # Work in radians for robust unwrapping, then convert to degrees
    # Roll and pitch: subtract GT initial (show relative change)
    roll_gt = (roll_gt - roll_gt[0]) * conv
    roll_raw = (roll_raw - roll_gt[0]/conv) * conv  # subtract GT initial in rad then convert
    roll_net = (roll_net - roll_gt[0]/conv) * conv

    pitch_gt = (pitch_gt - pitch_gt[0]) * conv
    pitch_raw = (pitch_raw - pitch_gt[0]/conv) * conv
    pitch_net = (pitch_net - pitch_gt[0]/conv) * conv

    # Yaw: align to GT initial and wrap into [-180, 180] degrees (avoid global unwrapping)
    yaw_gt_rad = yaw_gt
    yaw_raw_rad = yaw_raw
    yaw_net_rad = yaw_net
    yaw_offset = yaw_gt_rad[0]

    # compute deg and wrap to [-180,180]
    def wrap_deg(rad_arr, offset_rad):
        deg = (rad_arr - offset_rad) * conv
        # wrap to [-180,180]
        wrapped = (deg + 180.0) % 360.0 - 180.0
        return wrapped

    yaw_gt = wrap_deg(yaw_gt_rad, yaw_offset)
    yaw_raw = wrap_deg(yaw_raw_rad, yaw_offset)
    yaw_net = wrap_deg(yaw_net_rad, yaw_offset)

    # Convert mask to numpy for plotting
    # (mask may come from a different stage — check sizes)
    mask_np = m.cpu().numpy()

    # Define time array to the length of the angle arrays by default
    time = range(len(roll_gt))

    # Debug: print sizes/shapes to help trace mismatches
    try:
        seq_dir = os.path.join(output_dir, seq_name)
        os.makedirs(seq_dir, exist_ok=True)
    except Exception:
        seq_dir = output_dir

    debug_msg = (
        f"[diagnostic] seq={seq_name} | "
        f"len(roll_gt)={len(roll_gt)}, len(roll_raw)={len(roll_raw)}, len(roll_net)={len(roll_net)}, "
        f"mask_len={len(mask_np)}"
    )
    print(debug_msg)

    # Save diagnostics so user can inspect arrays that caused mismatch
    try:
        diag_path = os.path.join(seq_dir, "diagnostics.npy")
        np.savez_compressed(
            diag_path,
            roll_gt=roll_gt,
            roll_raw=roll_raw,
            roll_net=roll_net,
            pitch_gt=pitch_gt,
            pitch_raw=pitch_raw,
            pitch_net=pitch_net,
            yaw_gt=yaw_gt,
            yaw_raw=yaw_raw,
            yaw_net=yaw_net,
            mask=mask_np,
        )
        print(f"Saved diagnostics to {diag_path}.npz")
    except Exception as e:
        print(f"Failed to save diagnostics: {e}")

    # If sizes differ, align everything to the minimum common length and warn
    lens = [len(roll_gt), len(roll_raw), len(roll_net), len(mask_np)]
    min_len = int(min(lens))
    if any(l != min_len for l in lens):
        print(f"[warning] size mismatch detected, aligning all arrays to min_len={min_len}")
        roll_gt = roll_gt[:min_len]
        pitch_gt = pitch_gt[:min_len]
        yaw_gt = yaw_gt[:min_len]
        roll_raw = roll_raw[:min_len]
        pitch_raw = pitch_raw[:min_len]
        yaw_raw = yaw_raw[:min_len]
        roll_net = roll_net[:min_len]
        pitch_net = pitch_net[:min_len]
        yaw_net = yaw_net[:min_len]
        mask_np = mask_np[:min_len]
        time = range(min_len)

    # Plot roll, pitch, yaw for each rotation matrix
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    for i, (angle_gt, angle_raw, angle_net, label) in enumerate(
        zip([roll_gt, pitch_gt, yaw_gt], [roll_raw, pitch_raw, yaw_raw], [roll_net, pitch_net, yaw_net], ["Roll (deg)", "Pitch (deg)", "Yaw (deg)"])
    ):
        axes[i].plot(time, angle_gt, label="Ground Truth (R_gt)", color="blue")
        axes[i].plot(time, angle_raw, label="Raw Gyro (R_raw)", color="orange")
        axes[i].plot(time, angle_net, label="Predicted Gyro (R_net)", color="green")

        # Use GT-based robust y-limits (percentiles) to ignore extreme noisy outliers when setting the y-axis
        try:
            gt_low, gt_high = np.percentile(angle_gt, [1, 99])
            pad = max(0.1, 0.1 * (gt_high - gt_low))
            vmin = gt_low - pad
            vmax = gt_high + pad
            axes[i].set_ylim(vmin, vmax)
        except Exception:
            pass

        axes[i].fill_between(time, np.nanmin([angle_gt.min(), angle_raw.min(), angle_net.min()]), np.nanmax([angle_gt.max(), angle_raw.max(), angle_net.max()]),
                             where=(mask_np[:len(time)] == 0), color="red", alpha=0.3, label="Invalid (Mask)")
        axes[i].set_ylabel(label)
        axes[i].legend()

    axes[-1].set_xlabel("Time (steps)")
    plt.suptitle(f"Rotation Matrices and Mask for Sequence: {seq_name}")
    plt.tight_layout()

    # Save the figure
    os.makedirs(output_dir, exist_ok=True)
    figure_path = os.path.join(output_dir, f"{seq_name}_rotation_matrices.png")
    plt.savefig(figure_path)
    plt.close(fig)
    print(f"Saved figure: {figure_path}")
    
def _mean_safe(values):
        vals = [float(v) for v in values if v is not None and not math.isnan(float(v))]
        return float(sum(vals) / len(vals)) if vals else float("nan")



run_dir     = learning_process.address
predata_dir = dataset_params['predata_dir']
dt          = train_params['loss']['dt']

data_test = dataset_class(**{**dataset_params, "mode": "test"})
seqs = getattr(data_test, "sequences", getattr(data_test, "seqs", dataset_params["test_seqs"]))

import os, pickle
def pload(path): 
    with open(path, 'rb') as f: return pickle.load(f)

print("\n=== AOE (deg) on TEST sequences (GPU) ===")
for seq in seqs:
    p_us = os.path.join(predata_dir, f"{seq}.p")
    p_gt = os.path.join(predata_dir, f"{seq}_gt.p")
    p_rs = os.path.join(run_dir,    seq, "results.p")
    if not (os.path.exists(p_us) and os.path.exists(p_gt) and os.path.exists(p_rs)):
        print(f"- {seq}: missing files, skipping"); continue

    d_us = pload(p_us)     # us: (T,6)
    d_gt = pload(p_gt)     # qs: (T,4) wxyz
    d_rs = pload(p_rs)     # hat_xs: (T,3) predicted gyro

    # omega_r = d_us['us'][:, :3]                   # raw gyro (rad/s)
    # omega_n = d_rs['hat_xs'][:, :3]               # net gyro
    # qs_gt   = d_gt['qs']                          # GT quats (wxyz)

    us      = d_us['us']
    xs      = d_us['xs']                                # has mask in xs[:,3]
    qs_gt   = d_gt['qs']
    omega_r = us[:, :3]                                 # raw gyro (rad/s)
    omega_n = d_rs['hat_xs'][:, :3]   

    # Use previous/base mask computed from the dataset's xs rather than the loss-produced mask
    j0 = dataset_params['min_train_freq']
    m = per_step_mask_from_base(xs, T=len(us), j0=j0, device=device)

    # # --- Quaternion continuity fix (avoid sign flips that create 360deg jumps) ---
    # try:
    #     qs = np.array(qs_gt, dtype=float)
    #     # enforce sign continuity: flip quaternion if dot(prev, cur) < 0
    #     dots = (qs[:-1] * qs[1:]).sum(axis=1)
    #     flip_count = 0
    #     for i in range(1, len(qs)):
    #         if np.dot(qs[i-1], qs[i]) < 0:
    #             qs[i] = -qs[i]
    #             flip_count += 1
    #     if flip_count:
    #         print(f"[info] corrected {flip_count} quaternion sign flips for sequence {seq}")

    #     # detect large rotation jumps between consecutive quaternions
    #     ips = np.abs((qs[:-1] * qs[1:]).sum(axis=1))
    #     ips = np.clip(ips, -1.0, 1.0)
    #     ang_rad = 2 * np.arccos(ips)
    #     ang_deg = ang_rad * 180.0 / np.pi
    #     big_idx = np.where(ang_deg > 45.0)[0]  # threshold for a suspicious jump
    #     if big_idx.size:
    #         print(f"[warning] detected {big_idx.size} large quaternion jumps (>45deg) at indices: {big_idx[:10]}")
    #         # mark neighboring steps as invalid in mask so they are excluded from plots/AOE
    #         # (only if mask length matches)
    #         if isinstance(m, torch.Tensor):
    #             m_cpu = m.cpu().numpy()
    #         else:
    #             m_cpu = np.array(m)
    #         for ii in big_idx:
    #             for kk in range(max(0, ii-1), min(len(m_cpu), ii+3)):
    #                 m_cpu[kk] = 0
    #         # send modified mask back to device tensor for downstream code
    #         try:
    #             m = torch.as_tensor(m_cpu, device=device)
    #         except Exception:
    #             m = torch.as_tensor(m_cpu)
    # except Exception as e:
    #     # if anything goes wrong, fall back to original quaternions
    #     print(f"[debug] quaternion continuity check failed: {e}")
    #     qs = qs_gt

    # R_gt  = rottraj_from_quats(qs)             # GPU
    R_gt  = rottraj_from_quats(qs_gt)   
    R_raw = integrate_rates_to_quats(omega_r, dt, qs_gt[0])  # GPU
    R_net = integrate_rates_to_quats(omega_n, dt, qs_gt[0])  # GPU

    # match lengths
    Tmatch = min(R_gt.shape[0], R_raw.shape[0], R_net.shape[0], m.shape[0])
    R_gt, R_raw, R_net = R_gt[:Tmatch], R_raw[:Tmatch], R_net[:Tmatch]
    m = m[:Tmatch]

    save_rotation_matrices_with_mask(R_gt, R_raw, R_net, m, seq_name=seq, output_dir=os.path.join(base_dir, "results/TUM"))
  

    # ===========================

    # masked AOE (exclude GT-occluded periods)
    aoe_raw = aoe_from_rotmats(R_gt, R_raw, mask=m)
    aoe_net = aoe_from_rotmats(R_gt, R_net, mask=m)
    print(f"- {seq}: raw={aoe_raw:.2f}  net={aoe_net:.2f}")
    # ================== write AOE results to YAML ==================
    # ================== write AOE results to YAML ==================


    # collect rows during the loop
    try:
        aoe_rows
    except NameError:
        aoe_rows = []

    aoe_rows.append({
        "sequence": seq,
        "aoe_raw_deg": float(aoe_raw),
        "aoe_net_deg": float(aoe_net),
    })

        # after the loop ends, write the YAML
        # (put this AFTER the for-loop over seqs)
    # ---- end-of-loop: save YAML ----
    
# summary stats
mean_raw = _mean_safe([r["aoe_raw_deg"] for r in aoe_rows])
mean_net = _mean_safe([r["aoe_net_deg"] for r in aoe_rows])

report = {
    "run_dir": run_dir,
    "dt_used_sec": float(dt),
    "base_hop_j0": int(dataset_params["min_train_freq"]),
    "num_sequences": len(aoe_rows),
    "results": aoe_rows,
    "summary": {
        "mean_aoe_raw_deg": mean_raw,
        "mean_aoe_net_deg": mean_net,
        "improvement_deg": (mean_raw - mean_net) if (not math.isnan(mean_raw) and not math.isnan(mean_net)) else None,
    }
}

# write YAML (fallback to JSON if PyYAML isn't installed)
out_path = os.path.join(run_dir, "aoe_results.yaml")
try:
    import yaml
    with open(out_path, "w") as f:
        yaml.safe_dump(report, f, sort_keys=False, allow_unicode=True)
    print(f"\nSaved AOE YAML: {out_path}")
except Exception as e:
    # fallback to JSON
    import json
    out_path_json = os.path.join(run_dir, "aoe_results.json")
    with open(out_path_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n(PyYAML not available: {e}) Saved AOE JSON instead: {out_path_json}")
# ==============================================================
