#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import numpy as np, math, pickle, os, matplotlib.pyplot as plt
from itertools import permutations, product

def quat_normalize(q): 
    n=np.linalg.norm(q)
    return q/n if n>0 else np.array([1.0,0,0,0])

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

def yaw_from_quat(q):
    R=quat_to_rotmat(q); return math.atan2(R[1,0], R[0,0])

def slerp(q0,q1,u):
    q0=quat_normalize(q0); q1=quat_normalize(q1)
    dot=np.dot(q0,q1); 
    if dot<0: q1=-q1; dot=-dot
    if dot>0.9995: return quat_normalize(q0+u*(q1-q0))
    th0=math.acos(np.clip(dot,-1,1)); s0=math.sin(th0*(1-u))/math.sin(th0); s1=math.sin(th0*u)/math.sin(th0)
    return quat_normalize(s0*q0+s1*q1)

def integrate_omega(omega, t, q0):
    q=np.zeros((len(t),4)); q[0]=quat_normalize(q0)
    for k in range(1,len(t)):
        dt=t[k]-t[k-1]
        w=0.5*(omega[k]+omega[k-1])
        dq=axis_angle_to_quat(w*dt)
        q[k]=quat_normalize(quat_mul(q[k-1], dq))
    return q

def integrate_phi(phi, q0):
    q=np.zeros((len(phi),4)); q[0]=quat_normalize(q0)
    for k in range(1,len(phi)):
        dq=axis_angle_to_quat(phi[k])
        q[k]=quat_normalize(quat_mul(q[k-1], dq))
    return q

# def yaw_error_trajectory(p_gt_xy, q_gt, q_cand):
#     yaw_gt=np.unwrap(np.array([yaw_from_quat(q) for q in q_gt]))
#     yaw_c =np.unwrap(np.array([yaw_from_quat(q) for q in q_cand]))
#     dyaw=yaw_c - yaw_gt
#     dp=np.diff(p_gt_xy,axis=0); out=np.zeros_like(p_gt_xy)
#     for k in range(len(dp)):
#         c,s=np.cos(dyaw[k]),np.sin(dyaw[k]); Rz=np.array([[c,-s],[s,c]]); out[k+1]=out[k]+(Rz@dp[k])
#     return out, np.sqrt(np.mean(dyaw**2))
# def yaw_error_trajectory(gt_xy, q_gt, q_cand):
#     """
#     Build 2D trajectory by rotating each GT XY increment by the **relative yaw**
#     between candidate and GT: R_err = R_gt^T R_cand. This is robust to
#     body→world vs world→body conventions and avoids absolute-yaw unwrap.
#     """
#     import numpy as np, math

#     # to 3x3 rotation matrices
#     def R(q):
#         w, x, y, z = q
#         return np.array([
#             [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
#             [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
#             [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)]
#         ])

#     dp = np.diff(gt_xy, axis=0)          # GT XY increments in world
#     out = np.zeros_like(gt_xy)
#     for k in range(len(dp)):
#         Rgt   = R(q_gt[k])
#         Rcand = R(q_cand[k])
#         Rerr  = Rgt.T @ Rcand            # relative rotation: GT -> candidate
#         # planar yaw from the error rotation
#         dyaw  = math.atan2(Rerr[1,0], Rerr[0,0])
#         c, s  = math.cos(dyaw), math.sin(dyaw)
#         Rz    = np.array([[c, -s],
#                           [s,  c]])
#         out[k+1] = out[k] + (Rz @ dp[k])
#     return out
def yaw_error_trajectory(gt_xy, q_gt, q_cand):
    """
    Build 2D trajectory by rotating each GT XY increment by the relative yaw
    between candidate and GT: R_err = R_gt^T R_cand. Returns (traj, yaw_rmse).
    """
    import numpy as np, math

    def R(q):
        w, x, y, z = q
        return np.array([
            [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w)],
            [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w)],
            [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y)]
        ])

    dp   = np.diff(gt_xy, axis=0)     # GT XY increments
    out  = np.zeros_like(gt_xy)
    dyaw = []

    for k in range(len(dp)):
        Rgt   = R(q_gt[k])
        Rcand = R(q_cand[k])
        Rerr  = Rgt.T @ Rcand                   # GT -> candidate
        dpsi  = math.atan2(Rerr[1,0], Rerr[0,0])# planar yaw error
        dyaw.append(dpsi)

        c, s = math.cos(dpsi), math.sin(dpsi)
        Rz   = np.array([[c, -s],
                         [s,  c]])
        out[k+1] = out[k] + (Rz @ dp[k])

    dyaw = np.asarray(dyaw, float)
    rmse = float(np.sqrt(np.mean(dyaw**2)))
    return out, rmse

def align_vec(t_ref,t_src,X):
    X=np.asarray(X); 
    if X.ndim==1: X=X[:,None]
    out=np.zeros((len(t_ref), X.shape[1]))
    for j in range(X.shape[1]):
        out[:,j] = np.interp(t_ref, t_src, X[:,j])
    return out

def slerp_interp(t_ref,t_src,Q):
    # quaternion interp using slerp between neighbors
    out=np.zeros((len(t_ref),4))
    idx=np.searchsorted(t_src,t_ref,side='left')
    idx=np.clip(idx,1,len(t_src)-1)
    t0,t1=t_src[idx-1],t_src[idx]
    u=np.divide(t_ref-t0,(t1-t0),out=np.zeros_like(t_ref),where=(t1>t0))
    for i,(k0,k1,ui) in enumerate(zip(idx-1,idx,u)):
        out[i]=slerp(Q[k0], Q[k1], float(ui))
    return out

def load_p_gt(path_gt):
    d=pickle.load(open(path_gt,'rb'))
    if 'gt' in d: d=d['gt']
    t = np.asarray(d['ts'] if 'ts' in d else d['t'], float)
    if t.max()>1e12: t*=1e-9
    p = np.asarray(d['ps'] if 'ps' in d else d['p'], float)
    q = np.asarray(d['qs'] if 'qs' in d else d['q'], float)
    if np.mean(np.abs(q[:,0])) < np.mean(np.abs(q[:,-1])): q=q[:,[3,0,1,2]]
    q = (q.T/np.linalg.norm(q,axis=1)).T
    n=min(len(t),len(p),len(q))
    return t[:n], p[:n], q[:n]

def load_p_imu(path_imu, t_ref=None):
    d=pickle.load(open(path_imu,'rb'))
    if 'imu' in d and isinstance(d['imu'], dict): d=d['imu']
    if 'us' in d:
        U=np.asarray(d['us'], float)
        a1,g1=U[:,:3],U[:,3:]; g2,a2=U[:,:3],U[:,3:]
        def score(a,g): 
            return abs(np.median(np.linalg.norm(a,axis=1))-9.81)+abs(np.median(np.linalg.norm(g,axis=1))-1)
        acc,gyro=(a1,g1) if score(a1,g1)<score(a2,g2) else (a2,g2)
    else:
        acc=np.asarray(d['acc'],float); gyro=np.asarray(d['gyro'],float)
    N=len(acc)
    t=None
    if 'ts' in d: t=np.asarray(d['ts'],float)
    elif 't' in d: t=np.asarray(d['t'],float)
    if t is not None and t.max()>1e12: t*=1e-9
    if t is None:
        if t_ref is not None and len(t_ref)==N: t=t_ref
        else:
            dt=1/200.0; start=t_ref[0] if (t_ref is not None and len(t_ref)>0) else 0.0
            t=start + np.arange(N)*dt
    else:
        n=min(len(t),N); t,acc,gyro=t[:n],acc[:n],gyro[:n]
    return t,acc,gyro

def pick_pred_omega(res):
    if 'hat_xs' in res:
        A = np.asarray(res['hat_xs'], float)
        return A[:, :3]
    for k in ('pred','omega_pred','net_us','xs_hat','y_hat','omega'):
        if k in res:
            arr = np.asarray(res[k], float)
            if arr.ndim==2 and arr.shape[1]>=3:
                return arr[:, :3]
    for v in res.values():
        arr=np.asarray(v)
        if arr.ndim==2 and arr.shape[1]>=3:
            return arr[:, :3]
    return None

def best_transform_and_mode(gp, t_i, q0, q_gi, p_gi):
    idxs = list(permutations([0,1,2], 3))
    signs = list(product([1,-1],[1,-1],[1,-1]))
    best = None
    for mode in ('omega','phi'):
        for perm in idxs:
            G = gp[:, perm]
            for s in signs:
                GG = G * np.array(s)[None,:]
                if mode=='omega':
                    q_c = integrate_omega(GG, t_i, q0)
                else:
                    q_c = integrate_phi(GG, q0)
                _, rmse = yaw_error_trajectory(p_gi[:,:2], q_gi, q_c)
                if (best is None) or (rmse < best[0]):
                    best = (rmse, mode, perm, s, q_c)
    return best

def plot_xy_nozoom(out_path, gt_xy, raw_xy, pred_xy, title):
    plt.figure(figsize=(8,8)); ax=plt.gca()
    ax.plot(gt_xy[:,0],gt_xy[:,1],'k',lw=2.5,label='Ground Truth')
    # ax.plot(raw_xy[:,0],raw_xy[:,1],color='#c265d1',lw=1.8,label='Raw IMU')
    ax.plot(pred_xy[:,0],pred_xy[:,1],color='#f6a012',lw=1.8,label='Predicted IMU (prop)')
    ax.set_aspect('equal'); ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.legend(loc='best'); ax.set_title(title)
    plt.tight_layout(); 
    plt.savefig(out_path,dpi=200); plt.close()

def make_xy_plot_nozoom(out_path, gt_xy, raw_xy, pred_xy, title):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(8,8)); ax = plt.gca()

    # trajectories
    ax.plot(gt_xy[:,0],  gt_xy[:,1],  color='black',   linewidth=2.5, label='Ground Truth')
    ax.plot(raw_xy[:,0], raw_xy[:,1], color='#c265d1', linewidth=1.8, label='Raw IMU')
    ax.plot(pred_xy[:,0],pred_xy[:,1],color='#f6a012', linewidth=1.8, label='Predicted IMU (prop)')

    # start markers (stars) — all at (0,0) after rebasing
    ax.scatter(0, 0, s=90, c='black',   marker='*', edgecolors='none', zorder=5, label='Start')

    # end markers (crosses)
    ax.scatter(gt_xy[-1,0],  gt_xy[-1,1],  c='black',   marker='x', s=60, zorder=5, label='End (GT)')
    ax.scatter(raw_xy[-1,0], raw_xy[-1,1], c="#65d177", marker='x', s=60, zorder=5, label='End (Raw)')
    ax.scatter(pred_xy[-1,0],pred_xy[-1,1],c="#24be16", marker='x', s=60, zorder=5, label='End (Pred)')

    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
    ax.set_title(title)
    # avoid duplicate legend entries
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), loc='best', frameon=True)
    plt.tight_layout(); plt.savefig(out_path, dpi=200); plt.close()


def rebase_to_common_start(gt_xy, raw_xy, pred_xy, mode="align_gt"):
    """
    mode="align_gt": shift raw/pred so their first point equals GT's first point,
                     then translate everything so GT start is at (0,0).
    mode="zero":    translate each to its own (0,0) start (all share origin after).
    """
    if mode == "align_gt":
        gt0   = gt_xy[0]
        raw_s = gt0 - raw_xy[0]
        pre_s = gt0 - pred_xy[0]
        gt_r  = gt_xy - gt0
        raw_r = (raw_xy + raw_s) - gt0
        pre_r = (pred_xy + pre_s) - gt0
        return gt_r, raw_r, pre_r
    else:  # "zero"
        return gt_xy - gt_xy[0], raw_xy - raw_xy[0], pred_xy - pred_xy[0]

def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--imu_p',required=True)
    ap.add_argument('--gt_p',required=True)
    ap.add_argument('--results_p',required=True)
    ap.add_argument('--seq_name',default='dataset-roomX')
    ap.add_argument('--out',default='traj_auto.png')
    a=ap.parse_args()

    t_g,p_g,q_g = load_p_gt(a.gt_p)
    t_i,acc_i,gyro_i = load_p_imu(a.imu_p, t_ref=t_g)

    res = pickle.load(open(a.results_p,'rb'))
    gp  = pick_pred_omega(res)
    if gp is None:
        raise ValueError("No predicted omega found in results.p")

    if len(gp)!=len(t_i):
        t_res=None
        for key in ('t','ts','time'):
            if key in res:
                t_res = np.asarray(res[key], float); break
        if t_res is not None and len(t_res):
            if t_res.max()>1e12: t_res *= 1e-9
            gp = np.vstack([np.interp(t_i, t_res, gp[:,j]) for j in range(3)]).T
        else:
            n=min(len(gp),len(t_i)); gp=gp[:n]; t_i=t_i[:n]; acc_i=acc_i[:n]; gyro_i=gyro_i[:n]

    p_gi = align_vec(t_i, t_g, p_g)
    q_gi = slerp_interp(t_i, t_g, q_g)
    q0   = q_gi[0]

    q_raw = integrate_omega(gyro_i, t_i, q0)
    gt_xy = p_gi[:,:2]
    raw_xy,_ = yaw_error_trajectory(gt_xy, q_gi, q_raw)

    rmse, mode, perm, sgn, q_pred = best_transform_and_mode(gp, t_i, q0, q_gi, p_gi)
    pred_xy,_ = yaw_error_trajectory(gt_xy, q_gi, q_pred)

    gt_xy, raw_xy, pred_xy = rebase_to_common_start(gt_xy, raw_xy, pred_xy, mode="align_gt")
    make_xy_plot_nozoom(a.out, gt_xy, raw_xy, pred_xy, a.seq_name)

    # plot_xy_nozoom(a.out, gt_xy, raw_xy, pred_xy, a.seq_name)
    print(f"Saved: {os.path.abspath(a.out)}")
    print(f"[auto] mode={mode}  perm={perm}  signs={sgn}  yaw_rmse(rad)={rmse:.4f}")

if __name__=='__main__':
    main()
