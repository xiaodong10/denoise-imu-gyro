import os,glob
import torch
import src_new.learning as lr
import src_new.networks as sn
import src_new.losses as sl
import src_new.dataset as ds
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401


from src_new.lie_algebra import SO3  # same SO3 utils the repo uses
from src_new.utils import pload     # pickle loader used in the repo
import pickle, math
import matplotlib.pyplot as plt


base_dir = os.path.dirname(os.path.realpath(__file__))
data_dir = 'data/TUM'
# delete_previous_parameters(param_dir)
# test a given network
# address = os.path.join(base_dir, 'results/TUM/2020_02_18_16_26_33')
# or test the last trained network
# address should be None to start from scratch, or 'last' to use the most
# recent run. Previously this was the string 'None' which made the code
# attempt to open a folder named 'None' and fail.

# res_runs_dir = os.path.join(base_dir, 'results/TUM')
# if os.path.isdir(res_runs_dir):
#     runs = [d for d in os.listdir(res_runs_dir)
#             if os.path.isdir(os.path.join(res_runs_dir, d))]
#     address = 'last' if runs else None
# else:
#     # no results dir yet: start from scratch
#     address = None
address = None
################################################################################
# Network parameters
################################################################################
# net_class = sn.GyroNet
# net_params = {
#     'in_dim': 6,
#     'out_dim': 3,
#     'c0': 16,
#     'dropout': 0.1,
#     'ks': [7, 7, 7, 7],
#     'ds': [4, 4, 4],
#     'momentum': 0.1,
#     'gyro_std': [0.2*np.pi/180, 0.2*np.pi/180, 0.2*np.pi/180],
# }

# Use TCN-based model instead of original GyroNet
net_class = sn.GyroTCN
# Use TCN-based add attention model 
# net_class = sn.GyroTCNAttn
net_params = {
    'in_dim': 6,
    'out_dim': 3,
    'c0': 16,             # base channel count
    'dropout': 0.1,
    'ks': [7, 7, 7, 7],   # TCN kernel size (we use ks[0])3 default.
    'ds': [4, 4, 4],      # kept for compatibility, not used inside GyroTCN
    'momentum': 0.1,
    'gyro_std': [1*np.pi/180, 2*np.pi/180, 5*np.pi/180],
    # extra TCN-specific params:
    'num_levels': 4,      # number of TCN blocks (receptive field)
    'causal': True,      # offline denoising (can see future) is False, online is True
}

################################################################################
# Dataset parameters
################################################################################
dataset_class = ds.TUMVIDataset
dataset_params = {
    # where are raw data ?
    'data_dir': data_dir,
    # where record preloaded data ?
    'predata_dir': os.path.join(base_dir, 'data/TUM'),
    # set train, val and test sequence
    'train_seqs': [
        'dataset-room1',
        # 'dataset-room2',
        'dataset-room3',
        'dataset-room5',
        ],
    'val_seqs': [
        'dataset-room2',
        # 'dataset-room4',
        # 'dataset-room6',
        ],
    'test_seqs': [
        # 'dataset-room2',
        'dataset-room4',
        'dataset-room6'
        ],
    # size of trajectory during training
    'N': 32 * 500, # should be integer * 'max_train_freq'
    'min_train_freq': 16,
    'max_train_freq': 32,
}
################################################################################
# Training parameters
################################################################################
train_params = {
    'optimizer_class': torch.optim.Adam,
    'optimizer': {
        'lr': 0.01,
        'weight_decay': 1e-1,
        'amsgrad': False,
    },
    'loss_class': sl.GyroLoss,
    'loss': {
        'min_N': int(np.log2(dataset_params['min_train_freq'])),
        'max_N': int(np.log2(dataset_params['max_train_freq'])),
        'w':  1e6,
        # 'target': 'rotation matrix mask',
        'target': 'quaternion mask',
        'huber': 0.005,
        'dt': 0.005,
    },
    'scheduler_class': torch.optim.lr_scheduler.CosineAnnealingWarmRestarts,
    'scheduler': {
        'T_0': 600,
        'T_mult': 2,
        'eta_min': 1e-3,
    },
    'dataloader': {
        'batch_size': 10,
        'pin_memory': False,
        'num_workers': 0,
        'shuffle': False,
    },
    # frequency of validation step
    'freq_val': 600,
    # total number of epochs
    'n_epochs': 1800,
    # where record results ?
    'res_dir': os.path.join(base_dir, "results/TUM"),
    # where record Tensorboard log ?
    'tb_dir': os.path.join(base_dir, "results/runs/TUM"),
}
################################################################################
# Train on training data set
################################################################################
# learning_process = lr.GyroLearningBasedProcessing(train_params['res_dir'],
#    train_params['tb_dir'], net_class, net_params, None
#    train_params['loss']['dt'])
# learning_process.train(dataset_class, dataset_params, train_params)
################################################################################
# Test on full data set
################################################################################
learning_process = lr.GyroLearningBasedProcessing(train_params['res_dir'],
    train_params['tb_dir'], net_class, net_params, address=address,
    dt=train_params['loss']['dt'])
learning_process.train(dataset_class, dataset_params, train_params)

learning_process.test(dataset_class, dataset_params, ['test'])





# ===== AOE computation (paste right after test(...)) =====
import os, math, pickle, numpy as np, torch
import torch.nn.functional as F
from src.lie_algebra import SO3

device = torch.device('cuda:0')
dtype  = torch.double
try: SO3.Id = torch.eye(3, dtype=dtype, device=device)
except: pass

# ---------- helpers ----------
def q_continuous_wxyz(qs_any):
    """
    Ensure quaternion sign continuity (so dot(q[t-1], q[t]) >= 0).
    Accepts numpy array (T,4) or torch tensor (T,4). Returns same type.
    """
    if isinstance(qs_any, torch.Tensor):
        # keep device/dtype
        q = qs_any.detach().clone()
        for t in range(1, q.shape[0]):
            # torch.dot returns 0-dim tensor -> compare with 0.0
            if torch.dot(q[t-1], q[t]) < 0:
                q[t] = -q[t]
        return q
    else:
        # assume numpy
        q = qs_any.copy()
        for t in range(1, q.shape[0]):
            if np.dot(q[t-1], q[t]) < 0.0:
                q[t] = -q[t]
        return q


def rottraj_from_quats(qs_np):
    qs = torch.as_tensor(qs_np, device=device, dtype=dtype)
    qs = SO3.qnorm(qs)
    return SO3.from_quaternion(qs, ordering='wxyz')  # (T,3,3)

def integrate_rates_to_quats(omega, dt, q0):
    phi = torch.as_tensor(omega, device=device, dtype=dtype) * dt
    dR  = SO3.exp(phi)
    q0b = SO3.qnorm(torch.as_tensor(q0, device=device, dtype=dtype).unsqueeze(0))
    R0  = SO3.from_quaternion(q0b, ordering='wxyz')[0]
    T   = phi.shape[0]
    R   = torch.empty((T+1,3,3), dtype=dtype, device=device)
    R[0]= R0
    for t in range(T): R[t+1] = R[t] @ dR[t]
    return R

def aoe_from_rotmats(R_gt, R_est, mask=None):
    # align initial frame
    A = R_gt[0] @ R_est[0].T
    R_est = torch.einsum('ij,tjk->tik', A, R_est)
    R_err = torch.einsum('tij,tjk->tik', R_gt.transpose(1,2), R_est)
    xi    = SO3.log(R_err)            # (T,3)
    if mask is not None:
        xi = xi[mask[:xi.shape[0]]]
    aoe   = torch.sqrt((xi**2).sum(1).mean())
    return float((aoe * 180.0/np.pi).item())

def per_step_mask_from_base(xs, T, j0, device):
    # xs: (T-j0,4) last col is base-hop mask ∈{0,1}
    base = torch.as_tensor(xs[:,3] > 0.5, device=device)
    m = torch.zeros(T+1, dtype=torch.int32, device=device)
    idx = torch.nonzero(base, as_tuple=False).flatten()
    if idx.numel():
        one = torch.ones_like(idx, dtype=torch.int32, device=device)
        m.index_add_(0, idx, one)
        m.index_add_(0, idx + j0 + 1, -one)
    return (torch.cumsum(m, dim=0)[:T] > 0)

def smooth_rotations_so3_masked(R, mask, win=11, weight='uniform'):
    """
    Log–exp smoothing on SO(3) with an optional validity mask.
    R    : (T,3,3) torch.double (or float), on any device
    mask : (T,) bool tensor (True => GT valid at that step)
    win  : odd int, window length (e.g., 11)
    weight: 'uniform' or 'tri' (triangular weights, denser near center)
    returns: R_s (T,3,3) on same device/dtype as R
    """
    assert win % 2 == 1, "window must be odd"
    T = R.shape[0]
    k = win // 2
    R_s = torch.empty_like(R)
    device, dtype = R.device, R.dtype

    # prebuild triangular weights if requested
    if weight == 'tri':
        tri = torch.arange(1, k+2, device=device, dtype=dtype)  # [1,2,...,k+1]
        tri = torch.cat([tri, tri[-2::-1]])                      # symmetric length 2k+1

    for t in range(T):
        # local window indices
        i0 = max(0, t - k)
        i1 = min(T, t + k + 1)
        idx = torch.arange(i0, i1, device=device)

        # select only valid neighbors (including center if desired)
        mloc = mask[idx]
        if mloc.sum() == 0:
            # no valid neighbors in the window -> fall back to identity correction
            R_s[t] = R[t]
            continue

        # relative rotations at R[t]: R_rel_j = R_t^T R_j
        RtT = R[t].transpose(0, 1)                    # (3,3)
        R_nei = R[idx][mloc]                          # (M,3,3) M = number of valid neighbors
        R_rel = torch.einsum('ij,tjk->tik', RtT, R_nei)  # (M,3,3)

        # map to tangent: φ_j = log(R_rel_j) ∈ R^3
        phi = SO3.log(R_rel)                          # (M,3)

        # weights
        if weight == 'uniform':
            w = torch.ones((phi.shape[0], 1), device=device, dtype=dtype)
        elif weight == 'tri':
            w_full = tri[(idx - t + k).long()]        # (win,) triangular weights centered at t
            w = w_full[mloc].unsqueeze(1).to(dtype)   # (M,1)
        else:
            raise ValueError("weight must be 'uniform' or 'tri'")

        w = w / (w.sum() + 1e-12)
        phi_bar = (w * phi).sum(0, keepdim=True)      # (1,3)

        # back to SO(3): R_s[t] = R[t] * exp(φ̄)
        R_s[t] = R[t] @ SO3.exp(phi_bar)[0]

    return R_s

def _mean_safe(vals):
    x = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
    return float(sum(x)/len(x)) if x else float('nan')



# ---- small utilities ----
def _to_np(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)

# def _time_vector(T, dt=None, ts=None, units="s"):
#     if ts is not None:
#         t = _to_np(ts)[:T]
#         label = "time (s)"
#     else:
#         assert dt is not None, "need dt if ts is None"
#         t = np.arange(T) * float(dt)
#         label = "time (s)"
#     if units == "min":
#         t = t / 60.0
#         label = "time (min)"
#     return t, label
def _time_vector(T, dt=None, ts=None, units="s"):
    if ts is not None:
        t = _to_np(ts)[:T].astype(float)
        if t.size:
            t -= t[0]            # zero the start
        label = "time (s)"
    else:
        assert dt is not None, "need dt if ts is None"
        t = np.arange(T, dtype=float) * float(dt)
        label = "time (s)"

    if units == "min":
        t /= 60.0
        label = "time (min)"
    return t, label

def _plot_mask_bands(ax, mask, t, color="lightgray", alpha=0.25):
    m = _to_np(mask).astype(bool)
    if m.shape[0] != t.shape[0]:
        L = min(len(m), len(t)); m, t = m[:L], t[:L]
    bad = ~m
    if not bad.any(): return
    edges  = np.diff(np.concatenate([[0], bad.view(np.int8), [0]]))
    starts = np.where(edges == 1)[0]
    ends   = np.where(edges == -1)[0]
    for s, e in zip(starts, ends):
        ax.axvspan(t[s], t[e-1], color=color, alpha=alpha, lw=0)

def euler_zyx_from_R_batch(R):   # returns radians, shape (T,3): [roll, pitch, yaw]
    R = _to_np(R)
    sy    = np.sqrt(R[:,2,1]**2 + R[:,2,2]**2)
    pitch = np.arctan2(-R[:,2,0], sy)
    roll  = np.arctan2(R[:,2,1],  R[:,2,2])
    yaw   = np.arctan2(R[:,1,0],  R[:,0,0])
    return np.stack([roll, pitch, yaw], axis=1)

# ---- the plotter: one figure, 3 subplots (roll/pitch/yaw), 3 lines each ----
def plot_orientation_gt_smoothed(
    seq_name,
    R_gt_smoothed,     # (T,3,3) torch/np  - smoothed GT rotations
    R_est_raw,         # (T,3,3) torch/np  - orientation from raw gyro (integrated)
    R_est_net,         # (T,3,3) torch/np  - orientation from net gyro (integrated)
    dt=None, ts=None,  # dt in seconds or ts (seconds) for x-axis
    mask=None,         # (T,) bool per-step GT validity mask (optional)
    out_path="orientation_three_lines.png",
    units="min"
):
    # 1) match lengths
    T = min(R_gt_smoothed.shape[0], R_est_raw.shape[0], R_est_net.shape[0])
    Rg = R_gt_smoothed[:T]
    Rr = R_est_raw[:T]
    Rn = R_est_net[:T]
    if mask is not None: mask = mask[:T]

    # 2) time vector
    t, xlabel = _time_vector(T, dt=dt, ts=ts, units=units)

    # 3) Euler angles in degrees
    rpy_g = euler_zyx_from_R_batch(Rg) * 180/np.pi
    rpy_r = euler_zyx_from_R_batch(Rr) * 180/np.pi
    rpy_n = euler_zyx_from_R_batch(Rn) * 180/np.pi

    # 4) plot
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    labels = ["roll (deg)", "pitch (deg)", "yaw (deg)"]
    colors = dict(gt="#0F1011", raw="#d55e00", net="#41b547")

    for i, ax in enumerate(axes):
        ax.plot(t, rpy_g[:, i], lw=1.6, color=colors["gt"],  label="Ground Truth")
        ax.plot(t, rpy_r[:, i], lw=1.0, color=colors["raw"], label="Raw IMU")
        ax.plot(t, rpy_n[:, i], lw=1.2, color=colors["net"], label="Predicted IMU")
        if mask is not None:
            _plot_mask_bands(ax, mask, t, color="lightgray", alpha=0.25)
        ax.set_ylabel(labels[i]); ax.grid(True, alpha=0.25)
        if i == 0:
            ax.legend(loc="upper right", ncol=3, fontsize=12)
    axes[-1].set_xlabel(xlabel)
    fig.suptitle(f"Orientation — {seq_name}", y=0.995, fontsize=16)
    fig.tight_layout(rect=[0,0,1,0.97])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print("saved:", out_path)

def yaw_from_R_batch(Rs):
    """
    Rs: (T,3,3) rotation matrices.
    Returns yaw (rad) in [-pi, pi], using ZYX convention.
    """
    # yaw = atan2(R21, R11) when using Z-up with yaw about Z
    return np.arctan2(Rs[:,1,0], Rs[:,0,0])

# ==========================? Trajectory plotting ==========================
# ========= Trajectory helpers (NumPy/Torch safe) =========
import numpy as np, torch
import matplotlib.pyplot as plt

# -- quaternions --
def q_continuous_wxyz(qs, return_numpy=True):
    """
    Make quaternion signs continuous over time to avoid 180° flips.
    Accepts np.ndarray or torch.Tensor shaped (T,4) in [w,x,y,z].
    Returns NumPy by default; set return_numpy=False to get torch.Tensor.
    """
    is_torch = torch.is_tensor(qs)
    dev = qs.device if is_torch else None
    qn = qs.detach().cpu().numpy() if is_torch else np.asarray(qs, dtype=np.float64)
    qn = qn.copy()
    for t in range(1, qn.shape[0]):
        if np.dot(qn[t-1], qn[t]) < 0.0:
            qn[t] = -qn[t]
    n = np.linalg.norm(qn, axis=1, keepdims=True); n[n==0] = 1.0
    qn = qn / n
    return qn if (return_numpy or not is_torch) else torch.as_tensor(qn, dtype=torch.float64, device=dev)

# -- timestamps / units --
def ts_to_seconds(ts):
    """
    Convert timestamps to seconds (auto-detect ns/us/ms/seconds).
    """
    ts = np.asarray(ts, dtype=np.float64).ravel()
    if ts.size < 2: return ts
    d = np.median(np.diff(ts))
    if d > 1e6:   scale = 1e-9   # ns -> s
    elif d > 1e3: scale = 1e-6   # us -> s
    elif d > 1:   scale = 1e-3   # ms -> s
    else:         scale = 1.0    # already s
    return ts * scale

def detect_acc_units(acc_b):
    """
    Detect whether accel is in g or m/s^2 (rough heuristic).
    Returns (acc_mps2, units_str).
    """
    acc_b = np.asarray(acc_b, dtype=np.float64)
    med_norm = np.median(np.linalg.norm(acc_b, axis=1))
    if 0.5 < med_norm < 1.5:
        return acc_b * 9.80665, "g"
    elif 8.0 < med_norm < 11.5:
        return acc_b, "mps2"
    else:
        print(f"[warn] accel median norm ~{med_norm:.3f}; assuming m/s^2")
        return acc_b, "mps2"

# -- alignment --
def umeyama_rigid(A, B):
    """
    Rigid alignment (no scale). Find R,t so that (A R^T + t) ≈ B.
    Returns aligned A_new with shape (T,3).
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    muA, muB = A.mean(0), B.mean(0)
    A0, B0 = A - muA, B - muB
    U, S, Vt = np.linalg.svd(A0.T @ B0 / A.shape[0])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1; R = U @ Vt
    t = muB - (R @ muA)
    return (A @ R.T) + t

# -- bias estimation --
def estimate_acc_bias(acc_mps2, R_seq, ts_sec, gyro_b=None, omega_thresh=0.05):
    """
    Estimate constant accelerometer bias.
    R_seq: (T,3,3) world<-body. ts_sec only used for consistency.
    Returns b (3,).
    """
    import numpy as np, torch

    acc = np.asarray(acc_mps2, dtype=np.float64)
    R   = R_seq.detach().cpu().numpy() if torch.is_tensor(R_seq) else np.asarray(R_seq, dtype=np.float64)

    T = min(len(acc), len(R))
    acc, R = acc[:T], R[:T]

    g_w = np.array([0., 0., 9.80665], dtype=np.float64)
    # R^T g_w for ALL frames (T,3)
    Rt_g_all = np.einsum('tji,j->ti', R, g_w)

    # Pick static frames
    if gyro_b is not None:
        w = np.asarray(gyro_b, dtype=np.float64)[:T]
        static = (np.linalg.norm(w, axis=1) < omega_thresh)
    else:
        static = (np.linalg.norm(np.gradient(acc, axis=0), axis=1) < 0.2)

    idx = np.where(static)[0]

    if idx.size >= 50:
        # mean over static frames
        return np.mean(acc[idx] - Rt_g_all[idx], axis=0)
    else:
        # robust median over ALL frames (no broadcasting issues)
        return np.median(acc - Rt_g_all, axis=0)


# -- calibrated dead-reckoning (visualization) --
def dead_reckon_positions_calibrated(acc_mps2, R_seq, ts_sec,
                                     use_R_world_from_body=True, z_up=True, bias=None):
    """
    Strapdown: a_w = R @ (acc - b) - g_w  (if use_R_world_from_body=True).
    Inputs can be NumPy or Torch. Returns NumPy P (T,3).
    NOTE: This is for visualization; expect drift without a full INS.
    """
    # tensors
    if torch.is_tensor(R_seq):
        R = R_seq.detach().to(torch.float64); device = R.device
    else:
        R = torch.as_tensor(np.asarray(R_seq), dtype=torch.float64); device = R.device
    A = torch.as_tensor(np.asarray(acc_mps2), dtype=torch.float64, device=device)
    ts_sec = np.asarray(ts_sec, dtype=np.float64).ravel()
    dts = torch.as_tensor(np.diff(ts_sec, prepend=ts_sec[0]), dtype=torch.float64, device=device)

    T = min(A.shape[0], R.shape[0], dts.shape[0])
    gmag = 9.80665
    g_w = torch.tensor([0., 0., gmag if z_up else -gmag], dtype=torch.float64, device=device)
    b = torch.zeros(3, dtype=torch.float64, device=device) if bias is None \
        else torch.as_tensor(np.asarray(bias), dtype=torch.float64, device=device)

    P = torch.zeros((T,3), dtype=torch.float64, device=device)
    v = torch.zeros(3, dtype=torch.float64, device=device)
    p = torch.zeros(3, dtype=torch.float64, device=device)

    for t in range(T):
        a_b = A[t] - b
        a_w = (R[t] @ a_b - g_w) if use_R_world_from_body else (R[t].T @ a_b - g_w)
        v = v + a_w * dts[t]
        p = p + v   * dts[t]
        P[t] = p

    return P.detach().cpu().numpy()

# -- plotting --
def plot_xy_positions(seq, P_raw, P_net, P_gt, out_path, decim=1, equal_axis=True):
    colors = {"GT": "k", "raw": "r", "net": "#4169E1"}
    styles = {"GT": "-", "raw": "--", "net": "-."}
    plt.figure(figsize=(6.2,5.6))
    if P_gt is not None:
        x, y = P_gt[::decim,0], P_gt[::decim,1]
        plt.plot(x, y, styles["GT"], color=colors["GT"], lw=1.8, label="GT")
        plt.scatter([x[0]],[y[0]], s=40, color="green", label="start")
        plt.scatter([x[-1]],[y[-1]], s=60, marker="X", color="red", label="end")
    if P_raw is not None:
        plt.plot(P_raw[::decim,0], P_raw[::decim,1], styles["raw"], color=colors["raw"], lw=1.5, label="IMU raw")
    if P_net is not None:
        plt.plot(P_net[::decim,0], P_net[::decim,1], styles["net"], color=colors["net"], lw=1.5, label="Predicted")
    if equal_axis: plt.gca().set_aspect("equal", adjustable="box")
    plt.grid(True, alpha=0.35, linestyle='--')
    plt.xlabel("x (m)"); plt.ylabel("y (m)")
    plt.title(f"{seq} – XY trajectory")
    plt.legend(frameon=False, loc="best")
    plt.tight_layout(); plt.savefig(out_path, dpi=220); plt.close()

def plot_3d_positions(seq, P_raw, P_net, P_gt, out_path, decim=1):
    from mpl_toolkits.mplot3d import Axes3D  # noqa:F401
    colors = {"GT": "k", "raw": "r", "net": "#4169E1"}
    styles = {"GT": "-", "raw": "--", "net": "-."}
    fig = plt.figure(figsize=(7.2,6.2))
    ax = fig.add_subplot(111, projection='3d')
    if P_gt is not None:
        ax.plot(P_gt[::decim,0], P_gt[::decim,1], P_gt[::decim,2], styles["GT"], color=colors["GT"], lw=1.5, label="GT")
    if P_raw is not None:
        ax.plot(P_raw[::decim,0], P_raw[::decim,1], P_raw[::decim,2], styles["raw"], color=colors["raw"], lw=1.2, label="IMU raw")
    if P_net is not None:
        ax.plot(P_net[::decim,0], P_net[::decim,1], P_net[::decim,2], styles["net"], color=colors["net"], lw=1.2, label="Predicted")
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.set_title(f"{seq} – 3D trajectory"); ax.legend(loc="upper left", frameon=False)
    plt.tight_layout(); plt.savefig(out_path, dpi=220); plt.close()

def plot_gt_xy_only(seq, P_gt, out_path):
    """Paper-style GT-only XY plot (no IMU dead-reckoning)."""
    if P_gt is None: return
    x, y = P_gt[:,0], P_gt[:,1]
    plt.figure(figsize=(6.2,5.6))
    plt.plot(x, y, 'k', lw=1.8)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.grid(True, alpha=0.35, linestyle='--')
    plt.xlabel("x (m)"); plt.ylabel("y (m)")
    plt.title(f"{seq} – GT trajectory (XY)")
    plt.tight_layout(); plt.savefig(out_path, dpi=220); plt.close()
# =========================================================
# +++++++++++++++++++learning curve++++++++++++++++++++++

def plot_learning_curves(train_loss, val_loss, epochs, out_path):
    """
    Plot learning curves for training and validation loss.

    Args:
        train_loss (list): List of training loss values.
        val_loss (list): List of validation loss values.
        epochs (list): List of epoch numbers.
        out_path (str): Path to save the output plot.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_loss, label='Training Loss', color='blue')
    plt.plot(epochs, val_loss, label='Validation Loss', color='orange')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Learning Curves')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# # ---------- main loop ----------
# run_dir     = learning_process.address
# predata_dir = dataset_params['predata_dir']
# dt          = train_params['loss']['dt']

# data_test = dataset_class(**{**dataset_params, "mode": "test"})
# seqs = getattr(data_test, "sequences", getattr(data_test, "seqs", dataset_params["test_seqs"]))

# print("\n=== AOE (deg) on TEST sequences (GPU) ===")
# aoe_rows = []
# for seq in seqs:

#     out_dir = os.path.join(run_dir, seq)
#     os.makedirs(out_dir, exist_ok=True)

#     p_us = os.path.join(predata_dir, f"{seq}.p")
#     p_gt = os.path.join(predata_dir, f"{seq}_gt.p")
#     p_rs = os.path.join(run_dir,    seq, "results.p")
#     if not (os.path.exists(p_us) and os.path.exists(p_gt) and os.path.exists(p_rs)):
#         print(f"- {seq}: missing files, skipping"); continue

#     d_us = pickle.load(open(p_us, 'rb'))    # us: (T,6), xs: (T-j0,4)
#     d_gt = pickle.load(open(p_gt, 'rb'))    # qs: (T,4) wxyz, ts (sec) optional
#     d_rs = pickle.load(open(p_rs, 'rb'))    # hat_xs: (T,3)

#     us      = d_us['us']
#     xs      = d_us['xs']
#     qs_gt   = d_gt['qs']                    # (T,4) wxyz numpy
#     omega_r = us[:, :3]
#     omega_n = d_rs['hat_xs'][:, :3]
#     ts      = d_gt.get('ts', None)

#     ################################################################################
#     #    =============== AOE computation ===============
#     ################################################################################

#     # (A) per-step GT-valid mask from base-hop mask
#     j0 = dataset_params['min_train_freq']
#     m  = per_step_mask_from_base(xs, T=len(us), j0=j0, device=device)  # (T) bool

#     # (B) original GT rotations (with sign continuity)
#     qs_gt_cont = q_continuous_wxyz(qs_gt)
#     R_gt = rottraj_from_quats(qs_gt_cont)                               # (T,3,3)

#     # (C) smoothed GT on SO(3) using masked moving average
#     R_gt_s = smooth_rotations_so3_masked(R_gt, m, win=21)               # (T,3,3)

#     # (D) integrate raw & net with the SAME dt and initial quat
#     R_raw = integrate_rates_to_quats(omega_r, dt, qs_gt_cont[0])
#     R_net = integrate_rates_to_quats(omega_n, dt, qs_gt_cont[0])

#     # (E) match lengths & mask
#     Tmatch = min(R_gt.shape[0], R_gt_s.shape[0], R_raw.shape[0], R_net.shape[0], m.shape[0])
#     R_gt, R_gt_s, R_raw, R_net, m = R_gt[:Tmatch], R_gt_s[:Tmatch], R_raw[:Tmatch], R_net[:Tmatch], m[:Tmatch]

#     ################################################################################
#     # ++++++++++++++++++++plot trajectory++++++++++++++++++++
#     # 1) timestamps → seconds
#     ts = d_gt.get('ts', None)
#     ts_sec = ts_to_seconds(ts) if ts is not None else (np.arange(len(us))*float(dt))

#     # 2) continuous GT quats (if you need an initial quaternion elsewhere)
#     qs_gt_cont = q_continuous_wxyz(d_gt['qs'])

#     # 3) rotations (world<-body) you already compute:
#     R_raw = integrate_rates_to_quats(omega_r, dt, qs_gt_cont[0])
#     R_net = integrate_rates_to_quats(omega_n, dt, qs_gt_cont[0])

#     # 4) accelerometer in m/s^2 + constant bias estimate
#     acc_mps2, unit_str = detect_acc_units(us[:,3:6])
#     try:
#         bias_est = estimate_acc_bias(acc_mps2, R_raw, ts_sec, gyro_b=omega_r, omega_thresh=0.05)
#     except Exception as e:
#         print(f"[{seq}] bias estimate failed ({e}); using zeros")
#         bias_est = np.zeros(3, dtype=np.float64)

#     print(f"[{seq}] acc units={unit_str}, bias≈{bias_est}")

#     # 5) dead-reckoning (visualization)
#     P_raw = dead_reckon_positions_calibrated(acc_mps2, R_raw, ts_sec, use_R_world_from_body=True, z_up=True, bias=bias_est)
#     P_net = dead_reckon_positions_calibrated(acc_mps2, R_net, ts_sec, use_R_world_from_body=True, z_up=True, bias=bias_est)

#     # 6) ground truth positions (preferred for trajectory reference)
#     P_gt = d_gt.get("ps", None)

#     # 7) trim & align to GT for overlay
#     cands = [a for a in [P_gt, P_raw, P_net] if a is not None]
#     L = min(a.shape[0] for a in cands)
#     if P_gt is not None: P_gt = P_gt[:L]
#     P_raw, P_net = P_raw[:L], P_net[:L]
#     if P_gt is not None:
#         P_raw = umeyama_rigid(P_raw, P_gt)
#         P_net = umeyama_rigid(P_net, P_gt)

#     # 8) plots
#     xy_path  = os.path.join(out_dir, "trajectory_xy.png")
#     plot_xy_positions(seq, P_raw, P_net, P_gt, xy_path, decim=2)

#     xyz_path = os.path.join(out_dir, "trajectory_3d.png")
#     plot_3d_positions(seq, P_raw, P_net, P_gt, xyz_path, decim=2)

#     # (optional) paper-style GT-only plot
#     gt_xy_path = os.path.join(out_dir, "trajectory_xy_gt_only.png")
#     plot_gt_xy_only(seq, P_gt, gt_xy_path)

#     ################################################################################
#     # ++++++++++++++++++++plot orientation+++++++++++++++++++
# # 
#     plot_orientation_gt_smoothed(
#         seq_name=seq,
#         R_gt_smoothed=R_gt_s,          # from your SO(3) smoother
#         R_est_raw=R_raw,               # from integrate_rates_to_quats(raw)
#         R_est_net=R_net,               # from integrate_rates_to_quats(net)
#         dt=dt, ts=d_gt.get('ts', None),
#         mask=m,                        # per-step mask (optional)
#         out_path=os.path.join(out_dir, "smoothed_gt_orientation_plot.png"),
#         units="min"                    # or "s"
#     )

#     # (F) masked AOEs
#     aoe_raw_paper = aoe_from_rotmats(R_gt,   R_raw, mask=m)  # paper-fair (original GT)
#     aoe_net_paper = aoe_from_rotmats(R_gt,   R_net, mask=m)
#     aoe_raw_smooth= aoe_from_rotmats(R_gt_s, R_raw, mask=m)  # against smoothed GT (diagnostic)
#     aoe_net_smooth= aoe_from_rotmats(R_gt_s, R_net, mask=m)

#     print(f"- {seq}: raw(paper)={aoe_raw_paper:.2f}  net(paper)={aoe_net_paper:.2f} | raw(smooth)={aoe_raw_smooth:.2f}  net(smooth)={aoe_net_smooth:.2f}")

#     aoe_rows.append({
#         "sequence": seq,
#         "aoe_raw_deg_paper":   float(aoe_raw_paper),
#         "aoe_net_deg_paper":   float(aoe_net_paper),
#         "aoe_raw_deg_smooth":  float(aoe_raw_smooth),
#         "aoe_net_deg_smooth":  float(aoe_net_smooth),
#         "mask_coverage":       float(m.float().mean().item())
#     })

# # ---- save YAML/JSON ----
# report = {
#     "run_dir": run_dir,
#     "dt_used_sec": float(dt),
#     "base_hop_j0": int(dataset_params["min_train_freq"]),
#     "num_sequences": len(aoe_rows),
#     "results": aoe_rows,
#     "summary": {
#         "mean_aoe_raw_deg_paper":  _mean_safe([r["aoe_raw_deg_paper"]  for r in aoe_rows]),
#         "mean_aoe_net_deg_paper":  _mean_safe([r["aoe_net_deg_paper"]  for r in aoe_rows]),
#         "mean_aoe_raw_deg_smooth": _mean_safe([r["aoe_raw_deg_smooth"] for r in aoe_rows]),
#         "mean_aoe_net_deg_smooth": _mean_safe([r["aoe_net_deg_smooth"] for r in aoe_rows]),
#     }
# }
# out_path = os.path.join(run_dir, "aoe_results.yaml")
# try:
#     import yaml
#     with open(out_path, "w") as f: yaml.safe_dump(report, f, sort_keys=False, allow_unicode=True)
#     print(f"\nSaved AOE YAML: {out_path}")
# except Exception as e:
#     import json
#     out_path_json = os.path.join(run_dir, "aoe_results.json")
#     with open(out_path_json, "w") as f: json.dump(report, f, indent=2)
#     print(f"\n(PyYAML not available: {e}) Saved AOE JSON instead: {out_path_json}")
# # ==============================================================
# ---------- main loop ----------
run_dir     = learning_process.address
predata_dir = dataset_params['predata_dir']
dt          = float(train_params['loss']['dt'])

data_test = dataset_class(**{**dataset_params, "mode": "test"})
seqs = getattr(data_test, "sequences", getattr(data_test, "seqs", dataset_params["test_seqs"]))

print("\n=== AOE (deg) on TEST sequences (GPU) ===")
aoe_rows = []
for seq in seqs:
    out_dir = os.path.join(run_dir, seq)
    os.makedirs(out_dir, exist_ok=True)

    p_us = os.path.join(predata_dir, f"{seq}.p")
    p_gt = os.path.join(predata_dir, f"{seq}_gt.p")
    p_rs = os.path.join(run_dir,    seq, "results.p")
    if not (os.path.exists(p_us) and os.path.exists(p_gt) and os.path.exists(p_rs)):
        print(f"- {seq}: missing files, skipping"); 
        continue

    # ----- load -----
    d_us = pickle.load(open(p_us, 'rb'))    # us: (T,6), xs: (T-j0,4)
    d_gt = pickle.load(open(p_gt, 'rb'))    # qs: (T,4) wxyz, ts (sec or ns/us/ms) optional, ps: (T,3) optional
    d_rs = pickle.load(open(p_rs, 'rb'))    # hat_xs: (T,3)

    us      = d_us['us']                     # (Tu,6)
    xs      = d_us['xs']
    qs_gt   = d_gt['qs']                     # (Tg,4) wxyz
    omega_r = us[:, :3]                      # (Tu,3)
    omega_n = d_rs['hat_xs'][:, :3]          # (Trs,3)
    ts_raw  = d_gt.get('ts', None)           # (Tg,) or None
    P_gt    = d_gt.get('ps', None)           # (Tg,3) or None

    # ----- timestamps (seconds) for DR -----
    if ts_raw is not None:
        ts_sec = ts_to_seconds(ts_raw)       # auto-detect ns/us/ms
    else:
        ts_sec = np.arange(len(us), dtype=np.float64) * dt

    # ----- mask over IMU time base -----
    j0 = dataset_params['min_train_freq']
    m  = per_step_mask_from_base(xs, T=len(us), j0=j0, device=device)  # (Tu,) bool or torch.bool

    # ----- GT rotations (continuous) -----
    qs_gt_cont = q_continuous_wxyz(np.asarray(qs_gt, dtype=np.float64))    # (Tg,4)
    R_gt       = rottraj_from_quats(qs_gt_cont)                            # (Tg,3,3)

    # ----- integrate raw/net gyro to rotations (use same initial quat) -----
    R_raw_rot  = integrate_rates_to_quats(omega_r, dt, qs_gt_cont[0])      # (Tu,3,3)
    R_net_rot  = integrate_rates_to_quats(omega_n, dt, qs_gt_cont[0])      # (Trs,3,3)

    # ----- align everything to common Tmatch (IMU base) -----
    def _len(x): return x.shape[0] if x is not None else np.inf
    Tmatch = int(min(_len(R_raw_rot), _len(R_net_rot), _len(m), _len(ts_sec)))
    # rebase GT to IMU time as much as possible
    R_gt_aligned = R_gt[:min(_len(R_gt), Tmatch)]
    # smooth GT using IMU-length mask (crop first)
    m_imulike = (m[:Tmatch] if hasattr(m, 'shape') else m)
    R_gt_s    = smooth_rotations_so3_masked(R_gt_aligned, m_imulike, win=21)

    # trim rotations and mask to Tmatch
    R_raw_a = R_raw_rot[:Tmatch]
    R_net_a = R_net_rot[:Tmatch]
    m_a     = m[:Tmatch]
    ts_a    = ts_sec[:Tmatch]
    # P_gt can be trimmed later with trajectory set (may be shorter/longer than IMU)

    # ----- device-harmonize for AOE (torch) -----
    import torch
    def _to_torch(x):
        if isinstance(x, torch.Tensor): 
            return x.to(torch.float64)
        return torch.as_tensor(x, dtype=torch.float64)

    R_gt_t    = _to_torch(R_gt_aligned[:Tmatch])         # (Tmatch,3,3)
    R_gt_s_t  = _to_torch(R_gt_s[:Tmatch])               # (Tmatch,3,3)
    R_raw_t   = _to_torch(R_raw_a)                       # (Tmatch,3,3)
    R_net_t   = _to_torch(R_net_a)                       # (Tmatch,3,3)
    m_t       = _to_torch(m_a.bool() if m_a.dtype!=torch.bool else m_a)

    # ===================== ORIENTATION PLOT + AOE ======================
    # use the aligned tensors above for both plotting and AOE
    plot_orientation_gt_smoothed(
        seq_name=seq,
        R_gt_smoothed=R_gt_s_t.cpu().numpy(),
        R_est_raw=R_raw_t.cpu().numpy(),
        R_est_net=R_net_t.cpu().numpy(),
        dt=dt, ts=ts_a,
        mask=m_t.cpu().numpy(),
        out_path=os.path.join(out_dir, "smoothed_gt_orientation_plot.png"),
        units="min"
    )
    # # ===================== LEARNING CURVES PLOT ======================
 
    # plot_learning_curves(train_loss, val_loss, epochs, "learning_curves.png")


#     aoe_raw_paper  = aoe_from_rotmats(R_gt_t,   R_raw_t, mask=m_t)
#     aoe_net_paper  = aoe_from_rotmats(R_gt_t,   R_net_t, mask=m_t)
#     aoe_raw_smooth = aoe_from_rotmats(R_gt_s_t, R_raw_t, mask=m_t)
#     aoe_net_smooth = aoe_from_rotmats(R_gt_s_t, R_net_t, mask=m_t)

#     print(f"- {seq}: raw(paper)={aoe_raw_paper:.2f}  net(paper)={aoe_net_paper:.2f} | "
#           f"raw(smooth)={aoe_raw_smooth:.2f}  net(smooth)={aoe_net_smooth:.2f}")

#     aoe_rows.append({
#         "sequence": seq,
#         "aoe_raw_deg_paper":   float(aoe_raw_paper),
#         "aoe_net_deg_paper":   float(aoe_net_paper),
#         "aoe_raw_deg_smooth":  float(aoe_raw_smooth),
#         "aoe_net_deg_smooth":  float(aoe_net_smooth),
#         "mask_coverage":       float(m_t.float().mean().item())
#     })

# # ---- save YAML/JSON ----
# report = {
#     "run_dir": run_dir,
#     "dt_used_sec": float(dt),
#     "base_hop_j0": int(dataset_params["min_train_freq"]),
#     "num_sequences": len(aoe_rows),
#     "results": aoe_rows,
#     "summary": {
#         "mean_aoe_raw_deg_paper":  _mean_safe([r["aoe_raw_deg_paper"]  for r in aoe_rows]),
#         "mean_aoe_net_deg_paper":  _mean_safe([r["aoe_net_deg_paper"]  for r in aoe_rows]),
#         "mean_aoe_raw_deg_smooth": _mean_safe([r["aoe_raw_deg_smooth"] for r in aoe_rows]),
#         "mean_aoe_net_deg_smooth": _mean_safe([r["aoe_net_deg_smooth"] for r in aoe_rows]),
#     }
# }
# out_path = os.path.join(run_dir, "aoe_results.yaml")
# try:
#     import yaml
#     with open(out_path, "w") as f: yaml.safe_dump(report, f, sort_keys=False, allow_unicode=True)
#     print(f"\nSaved AOE YAML: {out_path}")
# except Exception as e:
#     import json
#     out_path_json = os.path.join(run_dir, "aoe_results.json")
#     with open(out_path_json, "w") as f: json.dump(report, f, indent=2)
#     print(f"\n(PyYAML not available: {e}) Saved AOE JSON instead: {out_path_json}")
# # ==============================================================
