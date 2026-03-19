#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, math, pickle, numpy as np, matplotlib.pyplot as plt

# ---------- Quaternion utilities ----------
def quat_normalize(q): n = np.linalg.norm(q); return q/n if n>0 else np.array([1.0,0,0,0])
def quat_mul(q1,q2):
    w1,x1,y1,z1=q1; w2,x2,y2,z2=q2
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2,
                     w1*x2+x1*w2+y1*z2-z1*y2,
                     w1*y2-x1*z2+y1*w2+z1*x2,
                     w1*z2+x1*y2-y1*x2+z1*w2])
def axis_angle_to_quat(omega_dt):
    th=np.linalg.norm(omega_dt)
    if th<1e-12: return np.array([1,0,0,0])
    ax=omega_dt/(th+1e-12); h=0.5*th; s=np.sin(h)
    return np.array([np.cos(h),ax[0]*s,ax[1]*s,ax[2]*s])
def quat_to_rotmat(q):
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def slerp(q0,q1,u):
    q0=quat_normalize(q0); q1=quat_normalize(q1)
    dot=np.dot(q0,q1)
    if dot<0: q1=-q1; dot=-dot
    if dot>0.9995: return quat_normalize(q0+u*(q1-q0))
    th0=math.acos(np.clip(dot,-1,1)); s0=math.sin(th0*(1-u))/math.sin(th0); s1=math.sin(th0*u)/math.sin(th0)
    return quat_normalize(s0*q0+s1*q1)

def integrate_gyro(omega,t,q0):
    q=np.zeros((len(t),4)); q[0]=quat_normalize(q0)
    for k in range(1,len(t)):
        dt=t[k]-t[k-1]; w=0.5*(omega[k]+omega[k-1])
        dq=axis_angle_to_quat(w*dt); q[k]=quat_normalize(quat_mul(q[k-1],dq))
    return q

# ---------- Loaders ----------
def load_p_gt(path_gt):
    d=pickle.load(open(path_gt,'rb'))
    if 'gt' in d: d=d['gt']
    if 'ts' in d: t = np.asarray(d['ts'], float)
    elif 't' in d: t = np.asarray(d['t'], float)
    else: raise KeyError("no 'ts'/'t' in *_gt.p")
    if t.size and t.max()>1e12: t*=1e-9
    if 'ps' in d: p=np.asarray(d['ps'], float)
    elif 'p' in d: p=np.asarray(d['p'], float)
    else: raise KeyError("no 'ps'/'p' in *_gt.p")
    if 'qs' in d: q=np.asarray(d['qs'], float)
    elif 'q' in d: q=np.asarray(d['q'], float)
    else: raise KeyError("no 'qs'/'q' in *_gt.p")
    if np.mean(np.abs(q[:,0])) < np.mean(np.abs(q[:,-1])): q=q[:,[3,0,1,2]]
    q=(q.T/np.linalg.norm(q,axis=1)).T
    n = min(len(t), len(p), len(q)); return t[:n], p[:n], q[:n]

def load_p_imu(path_imu, t_ref=None):
    d=pickle.load(open(path_imu,'rb'))
    if 'imu' in d and isinstance(d['imu'], dict): d=d['imu']
    if 'us' in d:
        U=np.asarray(d['us'],float)
        if U.ndim!=2 or U.shape[1]!=6:
            raise ValueError("unexpected 'us' shape; expected (N,6)")
        a1,g1=U[:,:3],U[:,3:]; g2,a2=U[:,:3],U[:,3:]
        def score(a,g): return abs(np.median(np.linalg.norm(a,axis=1))-9.81)+abs(np.median(np.linalg.norm(g,axis=1))-1)
        acc,gyro=(a1,g1) if score(a1,g1)<score(a2,g2) else (a2,g2)
    else:
        acc = np.asarray(d['acc'], float); gyro= np.asarray(d['gyro'], float)
    N=len(acc)
    if 'ts' in d: t=np.asarray(d['ts'], float)
    elif 't' in d: t=np.asarray(d['t'], float)
    else: t=None
    if t is not None and t.size and t.max()>1e12: t*=1e-9
    if t is None:
        if t_ref is not None and len(t_ref)==N:
            t = t_ref; print("[info] used gt['ts'] as IMU timestamps (IMU-aligned).")
        else:
            dt=1/200.0; start = t_ref[0] if (t_ref is not None and len(t_ref)>0) else 0.0
            t = start + np.arange(N)*dt; print(f"[info] built IMU timestamps using 200 Hz (dt={dt:.5f}s).")
    else:
        n = min(len(t), N); t,acc,gyro = t[:n], acc[:n], gyro[:n]
    return t, acc, gyro

# ---------- Helpers ----------
def align_vec(t_ref,t_src,X):
    X=np.asarray(X); 
    if X.ndim==1: X=X[:,None]
    out=np.zeros((len(t_ref),X.shape[1]))
    for j in range(X.shape[1]): out[:,j]=np.interp(t_ref,t_src,X[:,j])
    return out
def align_quat(t_ref,t_src,Q):
    out=np.zeros((len(t_ref),4)); idx=np.searchsorted(t_src,t_ref,side='left'); idx=np.clip(idx,1,len(t_src)-1)
    t0,t1=t_src[idx-1],t_src[idx]; u=np.divide(t_ref-t0,(t1-t0),out=np.zeros_like(t_ref),where=(t1>t0))
    for i,(k0,k1,ui) in enumerate(zip(idx-1,idx,u)): out[i]=slerp(Q[k0],Q[k1],float(ui))
    return out

# ---------- Relative-yaw pseudo-trajectory ----------
def yaw_error_trajectory(gt_xy, q_gt, q_cand):
    import numpy as np, math
    def R(q):
        w,x,y,z = q
        return np.array([
            [1-2*(y*y+z*z), 2*(x*y - z*w),   2*(x*z + y*w)],
            [2*(x*y + z*w), 1-2*(x*x+z*z),   2*(y*z - x*w)],
            [2*(x*z - y*w), 2*(y*z + x*w),   1-2*(x*x+y*y)]
        ])
    dp = np.diff(gt_xy, axis=0)
    out = np.zeros_like(gt_xy)
    for k in range(len(dp)):
        Rgt, Rc = R(q_gt[k]), R(q_cand[k])
        Rerr = Rgt.T @ Rc
        dpsi = math.atan2(Rerr[1,0], Rerr[0,0])  # planar yaw error
        c, s = math.cos(dpsi), math.sin(dpsi)
        out[k+1] = out[k] + np.array([[c,-s],[s, c]]) @ dp[k]
    return out

# ---------- Rebase & plotting ----------
def rebase_to_common_start(gt_xy, raw_xy, pred_xy):
    gt0 = gt_xy[0]
    raw_xy = (raw_xy + (gt0 - raw_xy[0])) - gt0
    pred_xy= (pred_xy + (gt0 - pred_xy[0])) - gt0
    gt_xy  = gt_xy - gt0
    return gt_xy, raw_xy, pred_xy

def make_xy_plot_nozoom(out_path, gt_xy, raw_xy, pred_xy, title):
    plt.figure(figsize=(8,8)); ax=plt.gca()
    # ax.plot(gt_xy[:,0],  gt_xy[:,1],  color='"#0F1011"',   linewidth=2.5, label='Ground Truth')
    # # ax.plot(raw_xy[:,0], raw_xy[:,1], color='"#c265d1"', linewidth=1.8, label='Raw IMU')
    # # ax.plot(pred_xy[:,0],pred_xy[:,1],color='"#f6a012"', linewidth=1.8, label='Predicted IMU (prop)')

    # ax.plot(raw_xy[:,0], raw_xy[:,1], color='"#d55e00"', linewidth=1.8, label='Raw IMU')
    # ax.plot(pred_xy[:,0],pred_xy[:,1],color='"#41b547"', linewidth=1.8, label='Predicted IMU (prop)')
    # # markers
    # ax.scatter(0, 0, marker='o', s=90, c='black', zorder=5, label='Start')
    # ax.scatter(gt_xy[-1,0],  gt_xy[-1,1],  c='black',   marker='x', s=60, zorder=5, label='End (GT)')
    # ax.scatter(raw_xy[-1,0], raw_xy[-1,1], c='"#d55e00"', marker='x', s=60, zorder=5, label='End (Raw)')
    # ax.scatter(pred_xy[-1,0],pred_xy[-1,1],c='"#41b547"', marker='x', s=60, zorder=5, label='End (Pred)')

    col_gt   = '#0F1011'   # near-black
    col_raw  = '#d55e00'   # orange/red
    col_pred = '#41b547'   # green

    ax.plot(gt_xy[:,0],  gt_xy[:,1],  color=col_gt,   linewidth=2.5, label='Ground Truth')
    ax.plot(raw_xy[:,0], raw_xy[:,1], color=col_raw,  linewidth=1.8, label='Raw IMU')
    ax.plot(pred_xy[:,0],pred_xy[:,1],color=col_pred, linewidth=1.8, label='Predicted IMU (prop)')

    # start/end markers
    ax.scatter(0, 0, marker='o', s=90, c=col_gt, zorder=5, label='Start')
    ax.scatter(gt_xy[-1,0],  gt_xy[-1,1],  c=col_gt,   marker='x', s=60, zorder=5, label='End (GT)')
    ax.scatter(raw_xy[-1,0], raw_xy[-1,1], c=col_raw,  marker='x', s=60, zorder=5, label='End (Raw)')
    ax.scatter(pred_xy[-1,0],pred_xy[-1,1],c=col_pred, marker='x', s=60, zorder=5, label='End (Pred)')

    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')

    # colors = dict(gt="#0F1011", raw="#d55e00", net="#41b547")
    ax.set_title(title)
    # dedup legend entries
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), loc='best', frameon=True)
    plt.tight_layout(); plt.savefig(out_path,dpi=200); plt.close()
# +++++++++++++++


def make_xy_plot_nozoom_rawcompare(out_path, gt_xy, raw_xy, title):
    plt.figure(figsize=(8,8)); ax=plt.gca()
    # ax.plot(gt_xy[:,0],  gt_xy[:,1],  color='"#0F1011"',   linewidth=2.5, label='Ground Truth')
    # # ax.plot(raw_xy[:,0], raw_xy[:,1], color='"#c265d1"', linewidth=1.8, label='Raw IMU')
    # # ax.plot(pred_xy[:,0],pred_xy[:,1],color='"#f6a012"', linewidth=1.8, label='Predicted IMU (prop)')

    # ax.plot(raw_xy[:,0], raw_xy[:,1], color='"#d55e00"', linewidth=1.8, label='Raw IMU')
    # ax.plot(pred_xy[:,0],pred_xy[:,1],color='"#41b547"', linewidth=1.8, label='Predicted IMU (prop)')
    # # markers
    # ax.scatter(0, 0, marker='o', s=90, c='black', zorder=5, label='Start')
    # ax.scatter(gt_xy[-1,0],  gt_xy[-1,1],  c='black',   marker='x', s=60, zorder=5, label='End (GT)')
    # ax.scatter(raw_xy[-1,0], raw_xy[-1,1], c='"#d55e00"', marker='x', s=60, zorder=5, label='End (Raw)')
    # ax.scatter(pred_xy[-1,0],pred_xy[-1,1],c='"#41b547"', marker='x', s=60, zorder=5, label='End (Pred)')

    col_gt   = '#0F1011'   # near-black
    col_raw  = '#d55e00'   # orange/red
    col_pred = '#41b547'   # green

    ax.plot(gt_xy[:,0],  gt_xy[:,1],  color=col_gt,   linewidth=2.5, label='Ground Truth')
    ax.plot(raw_xy[:,0], raw_xy[:,1], color=col_raw,  linewidth=1.8, label='Raw IMU')
    # ax.plot(pred_xy[:,0],pred_xy[:,1],color=col_pred, linewidth=1.8, label='Predicted IMU (prop)')

    # start/end markers
    ax.scatter(0, 0, marker='o', s=90, c=col_gt, zorder=5, label='Start')
    ax.scatter(gt_xy[-1,0],  gt_xy[-1,1],  c=col_gt,   marker='x', s=60, zorder=5, label='End (GT)')
    ax.scatter(raw_xy[-1,0], raw_xy[-1,1], c=col_raw,  marker='x', s=60, zorder=5, label='End (Raw)')
    # ax.scatter(pred_xy[-1,0],pred_xy[-1,1],c=col_pred, marker='x', s=60, zorder=5, label='End (Pred)')

    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')

    # colors = dict(gt="#0F1011", raw="#d55e00", net="#41b547")
    ax.set_title(title)
    # dedup legend entries
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), loc='best', frameon=True)
    plt.tight_layout(); plt.savefig("raw_compare.png",dpi=200); plt.close()



def make_xy_plot_nozoom_netcompare(out_path, gt_xy, pred_xy, title):
    plt.figure(figsize=(8,8)); ax=plt.gca()
    # ax.plot(gt_xy[:,0],  gt_xy[:,1],  color='"#0F1011"',   linewidth=2.5, label='Ground Truth')
    # # ax.plot(raw_xy[:,0], raw_xy[:,1], color='"#c265d1"', linewidth=1.8, label='Raw IMU')
    # # ax.plot(pred_xy[:,0],pred_xy[:,1],color='"#f6a012"', linewidth=1.8, label='Predicted IMU (prop)')

    # ax.plot(raw_xy[:,0], raw_xy[:,1], color='"#d55e00"', linewidth=1.8, label='Raw IMU')
    # ax.plot(pred_xy[:,0],pred_xy[:,1],color='"#41b547"', linewidth=1.8, label='Predicted IMU (prop)')
    # # markers
    # ax.scatter(0, 0, marker='o', s=90, c='black', zorder=5, label='Start')
    # ax.scatter(gt_xy[-1,0],  gt_xy[-1,1],  c='black',   marker='x', s=60, zorder=5, label='End (GT)')
    # ax.scatter(raw_xy[-1,0], raw_xy[-1,1], c='"#d55e00"', marker='x', s=60, zorder=5, label='End (Raw)')
    # ax.scatter(pred_xy[-1,0],pred_xy[-1,1],c='"#41b547"', marker='x', s=60, zorder=5, label='End (Pred)')

    col_gt   = '#0F1011'   # near-black
    col_raw  = '#d55e00'   # orange/red
    col_pred = '#41b547'   # green

    ax.plot(gt_xy[:,0],  gt_xy[:,1],  color=col_gt,   linewidth=2.5, label='Ground Truth')
    # ax.plot(raw_xy[:,0], raw_xy[:,1], color=col_raw,  linewidth=1.8, label='Raw IMU')
    ax.plot(pred_xy[:,0],pred_xy[:,1],color=col_pred, linewidth=1.8, label='Predicted IMU (prop)')

    # start/end markers
    ax.scatter(0, 0, marker='o', s=90, c=col_gt, zorder=5, label='Start')
    ax.scatter(gt_xy[-1,0],  gt_xy[-1,1],  c=col_gt,   marker='x', s=60, zorder=5, label='End (GT)')
    # ax.scatter(raw_xy[-1,0], raw_xy[-1,1], c=col_raw,  marker='x', s=60, zorder=5, label='End (Raw)')
    ax.scatter(pred_xy[-1,0],pred_xy[-1,1],c=col_pred, marker='x', s=60, zorder=5, label='End (Pred)')

    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')

    # colors = dict(gt="#0F1011", raw="#d55e00", net="#41b547")
    ax.set_title(title)
    # dedup legend entries
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), loc='best', frameon=True)
    plt.tight_layout(); plt.savefig("net_compare.png",dpi=200); plt.close()
# -------------------aoe-------------------


def quat_to_R(q):
    """q = [w,x,y,z] -> 3x3 rotation (world<-body)."""
    w,x,y,z = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1-2*(x*x+z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1-2*(x*x+y*y)]
    ])

def yaw_error_series(qs_gt, qs_est):
    """
    qs_gt, qs_est: arrays of shape (T,4) in [w,x,y,z].
    Returns Δψ (T,) in radians, each in (-pi, pi].
    """
    T = min(len(qs_gt), len(qs_est))
    dpsi = np.zeros(T, dtype=float)
    for k in range(T):
        Rgt = quat_to_R(qs_gt[k])
        Rest = quat_to_R(qs_est[k])
        Rerr = Rgt.T @ Rest
        # planar yaw from the error rotation
        dpsi[k] = np.arctan2(Rerr[1,0], Rerr[0,0])
    return dpsi

def aoe_yaw(qs_gt, qs_est, mask=None, metric="rmse", out_units="deg"):
    """
    Returns yaw AOE (single number).
    - metric: 'rmse' or 'mae'
    - out_units: 'deg' or 'rad'
    """
    dpsi = yaw_error_series(qs_gt, qs_est)  # radians
    if mask is not None:
        m = np.asarray(mask).astype(bool)
        L = min(len(dpsi), len(m))
        dpsi = dpsi[:L][m[:L]]

    if metric.lower() == "rmse":
        val = np.sqrt(np.mean(dpsi**2))
    elif metric.lower() == "mae":
        val = np.mean(np.abs(dpsi))
    else:
        raise ValueError("metric must be 'rmse' or 'mae'")

    if out_units == "deg":
        val = np.degrees(val)
    return float(val)

def per_step_mask_from_predata(p_us_path, T, j0):
    """
    Read the training pickle (sequence.p) and expand xs[:,3] (hop-valid mask)
    to a per-step validity mask of length T. True => GT valid at that step.
    """
    d_us = pickle.load(open(p_us_path, "rb"))     # {'xs': (T-j0,4), 'us': (T,6)}
    xs = np.asarray(d_us["xs"], dtype=float)      # last col is the hop mask
    base = xs[:, 3] > 0.5                         # (T-j0,) window-valid flags

    # Range-add trick: mark [i, i+j0) for each valid hop i
    m = np.zeros(T, dtype=np.int32)
    idx = np.flatnonzero(base)
    np.add.at(m, idx, 1)                               # +1 at starts
    ends = idx + j0
    ends = ends[ends < T]
    np.add.at(m, ends, -1)                             # -1 at ends
    mask = np.cumsum(m) > 0                            # (T,)
    return mask

# ---------- Main ----------
def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--imu_p',required=True)
    ap.add_argument('--gt_p',required=True)
    ap.add_argument('--results_p',required=True)
    ap.add_argument('--seq_name',default='dataset-roomX')
    ap.add_argument('--duration_s',type=float,default=None, help="If set, plot only the first D seconds from start.")
    ap.add_argument('--out',default='traj_nozoom_markers.png')
    a=ap.parse_args()

    # Load GT and IMU
    t_g,p_g,q_g=load_p_gt(a.gt_p)
    t_i,acc_i,gyro_i=load_p_imu(a.imu_p,t_ref=t_g)


    T = len(t_i)
    # Choose j0 = min_train_freq used in your dataset creation
    j0 = 16  # or read from your dataset_params['min_train_freq']

    # Construct the path to the predata pickle for this sequence
    # e.g., if a.gt_p = ".../data/TUM/dataset-room4_gt.p" then:
    p_us_path = a.gt_p.replace("_gt.p", ".p")
    mask = per_step_mask_from_predata(p_us_path, T, j0)  




    # Load predicted omega: 'hat_xs' (first 3 columns) or fallbacks
    res=pickle.load(open(a.results_p,'rb'))
    gp=None
    if 'hat_xs' in res:
        gp = np.asarray(res['hat_xs'], float)[:, :3]
    else:
        for k in ('pred','omega_pred','net_us','xs_hat','y_hat'):
            if k in res:
                arr=np.asarray(res[k], float)
                if arr.ndim==2 and arr.shape[1]>=3:
                    gp = arr[:, :3]; break
        if gp is None:
            for v in res.values():
                arr=np.asarray(v)
                if arr.ndim==2 and arr.shape[1]>=3:
                    gp = arr[:, :3]; break
    if gp is None: raise ValueError("No predicted omega found in results.p (expected 'hat_xs').")

    # # Interp to IMU timeline if needed
    # if len(gp)!=len(t_i):
    #     t_res=None
    #     for key in ('t','ts','time'):
    #         if key in res:
    #             t_res = np.asarray(res[key], float); break
    #     if t_res is not None and t_res.size:
    #         if t_res.max()>1e12: t_res *= 1e-9
    #         gp = np.vstack([np.interp(t_i, t_res, gp[:,j]) for j in range(3)]).T
    #     else:
    #         n=min(len(gp),len(t_i)); gp=gp[:n]; t_i=t_i[:n]; acc_i=acc_i[:n]; gyro_i=gyro_i[:n]

    # # Crop to duration if requested
    if a.duration_s is not None and a.duration_s>0:
        t_end = t_i[0] + float(a.duration_s)
        idx_end = int(np.searchsorted(t_i, t_end, side='right'))
        t_i   = t_i[:idx_end]
        gyro_i= gyro_i[:idx_end]
        gp    = gp[:idx_end]
        # We will align GT to the shortened IMU later

    # Align GT to (possibly shortened) IMU time
    p_gi=align_vec(t_i,t_g,p_g); q_gi=align_quat(t_i,t_g,q_g)

    # Integrate orientations
    q0=q_gi[0]
    q_raw = integrate_gyro(gyro_i, t_i, q0)
    q_pred= integrate_gyro(gp,     t_i, q0)

    # Pseudo-trajectory via relative yaw
    gt_xy  = p_gi[:,:2]
    raw_xy = yaw_error_trajectory(gt_xy, q_gi, q_raw)
    pred_xy= yaw_error_trajectory(gt_xy, q_gi, q_pred)

    # Rebase and plot with markers
    gt_xy, raw_xy, pred_xy = rebase_to_common_start(gt_xy, raw_xy, pred_xy)
    make_xy_plot_nozoom(a.out, gt_xy, raw_xy, pred_xy, a.seq_name)
    make_xy_plot_nozoom_rawcompare(a.out, gt_xy, raw_xy, a.seq_name)
    make_xy_plot_nozoom_netcompare(a.out, gt_xy, pred_xy, a.seq_name)
    print("Saved:", os.path.abspath(a.out))

    # qs_gt   = q_gi          # (T,4) GT quaternions aligned to IMU time
    # qs_raw  = q_raw         # (T,4) from raw gyro integration
    # qs_pred = q_pred        # (T,4) from predicted gyro integration
    L = min(len(mask), len(q_gi), len(q_raw), len(q_pred))
    mask   = mask[:L]
    q_gt  = q_gi[:L]
    q_raw = q_raw[:L]
    q_pred= q_pred[:L]

    yaw_rmse_raw_deg  = aoe_yaw(q_gt, q_raw,  mask=mask, metric="rmse", out_units="deg")
    yaw_rmse_pred_deg = aoe_yaw(q_gt, q_pred, mask=mask, metric="rmse", out_units="deg")



    yaw_rmse_raw_rad  = aoe_yaw(q_gt, q_raw,  mask=mask, metric="rmse", out_units="rad")
    yaw_rmse_pred_rad  = aoe_yaw(q_gt, q_pred, mask=mask, metric="rmse", out_units="rad")


    # yaw_mae_pred_rad  = aoe_yaw(q_gt, q_pred, metric="mae", out_units="rad")

    yaw_mae_raw_rad  = aoe_yaw(q_gt, q_raw,  mask=mask, metric="mae", out_units="rad")
    yaw_mae_pred_rad  = aoe_yaw(q_gt, q_pred,  mask=mask, metric="mae", out_units="rad")

    print(f"Yaw RMSE: raw={yaw_rmse_raw_deg:.2f}°, pred={yaw_rmse_pred_deg:.2f}°")
    print(f"Yaw RMSE: raw={yaw_rmse_raw_rad:.2f} rad, pred={yaw_rmse_pred_rad:.2f} rad")
    print(f"Yaw MAE: raw={yaw_mae_raw_rad:.2f} rad, pred={yaw_mae_pred_rad:.2f} rad")

    
if __name__=='__main__': main()

# command line
# python test_tra_nozoom_markers_50s.py \
#       --imu_p data/TUM/dataset-room4.p   \
#       --gt_p  data/TUM/dataset-room4_gt.p  \
#       --results_p "$(ls -dt results/TUM/*/dataset-room4 2>/dev/null | head -1)/results.p" \
#       --seq_name room4  \
#       --duration_s 50 \
#       --out traj_room4_nozoom_markers_50111.png



# python test_tra_nozoom_markers_50s.py \
#   --imu_p data/TUM/dataset-room4.p \
#   --gt_p data/TUM/dataset-room4_gt.p \
#   --results_p results/TUM/Attention_OFF_2026_01_07_22_21_18/dataset-room4/results.p \
#   --seq_name Room4 \
#   --duration_s 80 \
#   --out attentionoff_room4_traj_comparison_80.png


# python test_tra_nozoom_markers_50s.py \
#   --imu_p data/TUM/dataset-room4.p \
#   --gt_p data/TUM/dataset-room4_gt.p \
#   --results_p results/TUM/TCN_OFF_2026_01_07_17_41_16/dataset-room4/results.p \
#   --seq_name Room4 \
#   --duration_s 40 \
#   --out TCNoff_room4_traj_comparison_40.png

# python test_tra_nozoom_markers_50s.py \
#   --imu_p data/TUM/dataset-room4.p \
#   --gt_p data/TUM/dataset-room4_gt.p \
#   --results_p results/TUM/2025_11_04_14_39_10/dataset-room4/results.p \
#   --seq_name Room4 \
#   --duration_s 40 \
#   --out GYRO_room4_traj_comparison_40.png



# results/TUM/Attention_OFF_2026_01_07_19_13_48
# results/TUM/Attention_OFF_2026_01_07_22_21_18 #used
# results/TUM/TCN_OFF_2026_01_07_17_41_16
# results/TUM/2025_11_04_14_39_10 # gyro-net
# results/TUM/2025_11_05_23_59_22# gyro-net