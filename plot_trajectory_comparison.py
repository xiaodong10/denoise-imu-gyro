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
    ax=omega_dt/th; h=0.5*th; s=np.sin(h)
    return np.array([np.cos(h),ax[0]*s,ax[1]*s,ax[2]*s])
def quat_to_rotmat(q):
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def yaw_from_quat(q): R=quat_to_rotmat(q); return math.atan2(R[1,0],R[0,0])
def slerp(q0,q1,u):
    q0,q1=quat_normalize(q0),quat_normalize(q1)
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
    n = min(len(t), len(p), len(q))
    return t[:n], p[:n], q[:n]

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
        acc = np.asarray(d['acc'], float)
        gyro= np.asarray(d['gyro'], float)

    N=len(acc)

    if 'ts' in d: t=np.asarray(d['ts'], float)
    elif 't' in d: t=np.asarray(d['t'], float)
    else: t = None

    if t is not None and t.size and t.max()>1e12: t*=1e-9

    if t is None:
        if t_ref is not None and len(t_ref)==N:
            t = t_ref
            print("[info] used gt['ts'] as IMU timestamps (IMU-aligned).")
        else:
            dt=1/200.0
            start = t_ref[0] if (t_ref is not None and len(t_ref)>0) else 0.0
            t = start + np.arange(N)*dt
            print(f"[info] built IMU timestamps using 200 Hz (dt={dt:.5f}s).")
    else:
        n = min(len(t), N)
        t,acc,gyro = t[:n], acc[:n], gyro[:n]

    return t, acc, gyro

# ---------- Helpers ----------
def align_vec(t_ref,t_src,X):
    X=np.asarray(X)
    if X.ndim==1: X=X[:,None]
    out=np.zeros((len(t_ref),X.shape[1]))
    for j in range(X.shape[1]): out[:,j]=np.interp(t_ref,t_src,X[:,j])
    return out
def align_quat(t_ref,t_src,Q):
    out=np.zeros((len(t_ref),4)); idx=np.searchsorted(t_src,t_ref,side='left'); idx=np.clip(idx,1,len(t_src)-1)
    t0,t1=t_src[idx-1],t_src[idx]; u=np.divide(t_ref-t0,(t1-t0),out=np.zeros_like(t_ref),where=(t1>t0))
    for i,(k0,k1,ui) in enumerate(zip(idx-1,idx,u)): out[i]=slerp(Q[k0],Q[k1],float(ui))
    return out

# ---------- Trajectory ----------
def yaw_error_trajectory(p_gt_xy,q_gt,q_cand):
    yaw_gt=np.unwrap(np.array([yaw_from_quat(q) for q in q_gt]))
    yaw_c =np.unwrap(np.array([yaw_from_quat(q) for q in q_cand]))
    dyaw=yaw_c - yaw_gt; dp=np.diff(p_gt_xy,axis=0); out=np.zeros_like(p_gt_xy)
    for k in range(len(dp)):
        c,s=np.cos(dyaw[k]),np.sin(dyaw[k]); Rz=np.array([[c,-s],[s,c]]); out[k+1]=out[k]+(Rz@dp[k])
    return out

# ---------- Plot (NO ZOOM) ----------
def make_xy_plot_nozoom(out_path, gt_xy, raw_xy, pred_xy, title):
    plt.figure(figsize=(8,8)); ax=plt.gca()
    ax.plot(gt_xy[:,0],gt_xy[:,1],'k',lw=2.5,label='Ground Truth')
    ax.plot(raw_xy[:,0],raw_xy[:,1],color='#c265d1',lw=1.8,label='Raw IMU')
    ax.plot(pred_xy[:,0],pred_xy[:,1],color='#f6a012',lw=1.8,label='Predicted IMU (prop)')
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
    ax.legend(loc='best'); ax.set_title(title)
    plt.tight_layout(); plt.savefig(out_path,dpi=200); plt.close()

# ---------- Main ----------
def main():
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--imu_p',required=True)
    ap.add_argument('--gt_p',required=True)
    ap.add_argument('--results_p',required=True)
    ap.add_argument('--seq_name',default='dataset-roomX')
    ap.add_argument('--out',default='traj_nozoom.png')
    a=ap.parse_args()

    # Load GT and IMU
    t_g,p_g,q_g=load_p_gt(a.gt_p)
    t_i,acc_i,gyro_i=load_p_imu(a.imu_p,t_ref=t_g)

    # Load predicted omega: results.p key is 'hat_xs' (first 3 columns)
    res=pickle.load(open(a.results_p,'rb'))
    if 'hat_xs' in res:
        gp = np.asarray(res['hat_xs'], float)[:, :3]
    else:
        # Fallback scan
        gp=None
        for k in ('pred','omega_pred','net_us','xs_hat','y_hat'):
            if k in res:
                arr=np.asarray(res[k], float)
                gp = arr[:, :3] if arr.ndim==2 and arr.shape[1]>=3 else None
                if gp is not None: break
        if gp is None:
            for v in res.values():
                arr=np.asarray(v)
                if arr.ndim==2 and arr.shape[1]>=3:
                    gp = arr[:, :3]; break
    if gp is None:
        raise ValueError("No predicted omega found in results.p (expected 'hat_xs').")

    # Interp to IMU timeline if needed
    if len(gp)!=len(t_i):
        t_res=None
        for key in ('t','ts','time'):
            if key in res:
                t_res = np.asarray(res[key], float); break
        if t_res is not None and t_res.size:
            if t_res.max()>1e12: t_res *= 1e-9
            gp = np.vstack([np.interp(t_i, t_res, gp[:,j]) for j in range(3)]).T
        else:
            n=min(len(gp),len(t_i)); gp=gp[:n]; t_i=t_i[:n]; acc_i=acc_i[:n]; gyro_i=gyro_i[:n]

    # Align GT to IMU time
    p_gi=align_vec(t_i,t_g,p_g); q_gi=align_quat(t_i,t_g,q_g)

    # Integrate orientations
    q0=q_gi[0]
    q_raw = integrate_gyro(gyro_i, t_i, q0)
    q_pred= integrate_gyro(gp,     t_i, q0)

    # Pseudo-trajectory
    gt_xy  = p_gi[:,:2]
    raw_xy = yaw_error_trajectory(gt_xy, q_gi, q_raw)
    pred_xy= yaw_error_trajectory(gt_xy, q_gi, q_pred)

    make_xy_plot_nozoom(a.out, gt_xy, raw_xy, pred_xy, a.seq_name)
    print("Saved:",os.path.abspath(a.out))

if __name__=='__main__': main()

# mkdir -p PLOTS

# python plot_trajectory_comparison.py \
#   --imu_p data/TUM/dataset-room6.p \
#   --gt_p data/TUM/dataset-room6_gt.p \
#   --results_p results/TUM/TCN_OFF_2026_01_07_17_54_38/dataset-room6/results.p \
#   --seq_name "Room 6 Trajectory" \
#   --out "PLOTS/room6_traj_comparison.png"

# TCN_OFF_2026_01_07_17_54_38/dataset-room6/net_rpys.npy \
# TCN_mark_2025_12_07_21_38_25