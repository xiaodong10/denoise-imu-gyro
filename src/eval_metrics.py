"""
Evaluation metrics for orientation: AOE (Absolute Orientation Error)
and ROE (Relative Orientation Error) as described in the paper.

Functions accept rotation inputs either as rotation matrices (shape (N,3,3))
or quaternions (shape (N,4)). Quaternion convention assumed by default is
[qx, qy, qz, qw] (vector part first, scalar last) because this project
uses the header order "qx qy qz qw" in its Open-VINS export.

Provided utilities:
- quat_to_rotmat(q, order='xyzw') -> (N,3,3)
- rotlog(R) -> (N,3)  : SO(3) logarithm map -> rotation vector (axis*angle)
- compute_aoe(R_est, R_gt) -> scalar AOE (radians) and per-sample vectors
- compute_roe_intervals(R_est, R_gt, deltas) -> dict with per-delta errors

The implementation is pure numpy and numerically-stable for small angles.
"""

from typing import Tuple, Dict, List
import numpy as np


def quat_to_rotmat(q: np.ndarray, order: str = 'xyzw') -> np.ndarray:
    """Convert quaternion(s) to rotation matrix/matrices.

    Args:
        q: array shape (4,) or (N,4). If (N,4) returns (N,3,3).
        order: 'xyzw' means (qx,qy,qz,qw) (default for this project),
               'wxyz' means (qw,qx,qy,qz).

    Returns:
        R: ndarray shape (3,3) or (N,3,3)
    """
    q = np.asarray(q)
    single = False
    if q.ndim == 1:
        q = q[None, :]
        single = True
    if q.shape[1] != 4:
        raise ValueError('quaternion must have shape (4,) or (N,4)')

    if order == 'xyzw':
        qx = q[:, 0]
        qy = q[:, 1]
        qz = q[:, 2]
        qw = q[:, 3]
    elif order == 'wxyz':
        qw = q[:, 0]
        qx = q[:, 1]
        qy = q[:, 2]
        qz = q[:, 3]
    else:
        raise ValueError("order must be 'xyzw' or 'wxyz'")

    # Precompute products
    xx = qx * qx
    yy = qy * qy
    zz = qz * qz
    ww = qw * qw
    xy = qx * qy
    xz = qx * qz
    xw = qx * qw
    yz = qy * qz
    yw = qy * qw
    zw = qz * qw

    N = q.shape[0]
    R = np.empty((N, 3, 3), dtype=np.float64)
    R[:, 0, 0] = ww + xx - yy - zz
    R[:, 0, 1] = 2 * (xy - zw)
    R[:, 0, 2] = 2 * (xz + yw)
    R[:, 1, 0] = 2 * (xy + zw)
    R[:, 1, 1] = ww - xx + yy - zz
    R[:, 1, 2] = 2 * (yz - xw)
    R[:, 2, 0] = 2 * (xz - yw)
    R[:, 2, 1] = 2 * (yz + xw)
    R[:, 2, 2] = ww - xx - yy + zz

    if single:
        return R[0]
    return R


def rotlog(R: np.ndarray) -> np.ndarray:
    """SO(3) logarithm map. Converts rotation matrix/matrices to rotation
    vectors (axis * angle) using a numerically-stable formula.

    Args:
        R: array shape (3,3) or (N,3,3)
    Returns:
        rvecs: array shape (3,) or (N,3) containing rotation vectors in radians
    """
    R = np.asarray(R)
    single = False
    if R.ndim == 2:
        R = R[None, ...]
        single = True
    if R.shape[-2:] != (3, 3):
        raise ValueError('R must have shape (3,3) or (N,3,3)')

    N = R.shape[0]
    rvecs = np.zeros((N, 3), dtype=np.float64)

    # trace
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    # cos(theta) = (trace(R) - 1) / 2
    cos_theta = (tr - 1.0) * 0.5
    # clamp
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    theta = np.arccos(cos_theta)

    # For small angles use first-order approximation
    small = theta < 1e-8
    non_small = ~small

    if np.any(non_small):
        th = theta[non_small]
        Rns = R[non_small]
        factor = th / (2.0 * np.sin(th))
        rx = factor * (Rns[:, 2, 1] - Rns[:, 1, 2])
        ry = factor * (Rns[:, 0, 2] - Rns[:, 2, 0])
        rz = factor * (Rns[:, 1, 0] - Rns[:, 0, 1])
        rvecs[non_small, 0] = rx
        rvecs[non_small, 1] = ry
        rvecs[non_small, 2] = rz

    if np.any(small):
        # Use approximation log(R) ~= vee(R - R^T)/2 for small theta
        Rs = R[small]
        rx = 0.5 * (Rs[:, 2, 1] - Rs[:, 1, 2])
        ry = 0.5 * (Rs[:, 0, 2] - Rs[:, 2, 0])
        rz = 0.5 * (Rs[:, 1, 0] - Rs[:, 0, 1])
        rvecs[small, 0] = rx
        rvecs[small, 1] = ry
        rvecs[small, 2] = rz

    if single:
        return rvecs[0]
    return rvecs


def ensure_rotmats(A: np.ndarray) -> np.ndarray:
    """Ensure input A is rotation matrices. Accepts:
    - (N,3,3) rotation matrices -> returned unchanged
    - (N,4) quaternions -> converted using quat_to_rotmat with default order
    - (N, ) error -> raises
    """
    A = np.asarray(A)
    if A.ndim == 3 and A.shape[1:] == (3, 3):
        return A.astype(np.float64)
    if A.ndim == 2 and A.shape[1] == 4:
        return quat_to_rotmat(A, order='xyzw')
    raise ValueError('Input must be rotation matrices (N,3,3) or quaternions (N,4)')


def compute_aoe(R_est: np.ndarray, R_gt: np.ndarray) -> Tuple[float, np.ndarray]:
    """Compute Absolute Orientation Error (AOE) as in the paper.

    AOE = sqrt( (1/M) * sum_n || log(R_gt[n].T @ R_est[n]) ||_2^2 )

    Args:
        R_est: estimated rotations (N,3,3) or (N,4)
        R_gt: ground-truth rotations (N,3,3) or (N,4)

    Returns:
        aoe: scalar (radians)
        per_sample_vecs: array (N,3) of rotation vectors (radians)
    """
    R_est = ensure_rotmats(R_est)
    R_gt = ensure_rotmats(R_gt)
    if R_est.shape[0] != R_gt.shape[0]:
        raise ValueError('R_est and R_gt must have same length')

    # R_err = R_gt^T @ R_est
    R_err = np.einsum('nij,njk->nik', np.transpose(R_gt, (0, 2, 1)), R_est)
    rvecs = rotlog(R_err)
    sq_norms = np.sum(rvecs ** 2, axis=1)
    aoe = np.sqrt(np.mean(sq_norms))
    return aoe, rvecs


def compute_roe_intervals(R_est: np.ndarray, R_gt: np.ndarray, deltas: List[int]) -> Dict[int, Dict[str, np.ndarray]]:
    """Compute Relative Orientation Error (ROE) for a list of integer sample
    intervals (deltas), i.e., compare relative rotation between i and i+delta.

    For each delta compute the array of errors for i=0..N-delta-1:
        deltaR_est = R_est[i].T @ R_est[i+delta]
        deltaR_gt  = R_gt[i].T  @ R_gt[i+delta]
        err_vec = rotlog(deltaR_gt.T @ deltaR_est)

    Args:
        R_est: (N,3,3) or (N,4)
        R_gt:  (N,3,3) or (N,4)
        deltas: list of positive integers (sample intervals)

    Returns:
        results: dict mapping delta -> {
            'vecs': (M,3) rotation vectors per sub-trajectory,
            'angles': (M,) norms of vecs (radians),
            'median': scalar,
            'mean': scalar,
            'percentiles': dict( p -> value )
        }
    """
    R_est = ensure_rotmats(R_est)
    R_gt = ensure_rotmats(R_gt)
    N = R_est.shape[0]
    results: Dict[int, Dict[str, np.ndarray]] = {}

    for delta in deltas:
        if delta <= 0 or delta >= N:
            results[delta] = {'vecs': np.zeros((0, 3)), 'angles': np.zeros((0,))}
            continue
        M = N - delta
        # compute relative rotations for all i: R_i^T R_{i+delta}
        Rel_est = np.einsum('nij,njk->nik', np.transpose(R_est[:M], (0, 2, 1)), R_est[delta:delta+M])
        Rel_gt = np.einsum('nij,njk->nik', np.transpose(R_gt[:M], (0, 2, 1)), R_gt[delta:delta+M])
        # error rotation for each pair: Rel_gt.T @ Rel_est
        Rel_err = np.einsum('nij,njk->nik', np.transpose(Rel_gt, (0, 2, 1)), Rel_est)
        vecs = rotlog(Rel_err)
        angles = np.linalg.norm(vecs, axis=1)
        median = float(np.median(angles))
        mean = float(np.mean(angles))
        percentiles = {p: float(np.percentile(angles, p)) for p in (25, 50, 75)}
        results[delta] = {
            'vecs': vecs,
            'angles': angles,
            'median': median,
            'mean': mean,
            'percentiles': percentiles
        }
    return results


if __name__ == '__main__':
    # simple smoke-test demonstrating usage
    print('eval_metrics module loaded')
    # create identity and small rotation sequence
    q_id = np.array([0.0, 0.0, 0.0, 1.0])
    R_id = quat_to_rotmat(q_id[None, :])
    # small rotation about z
    theta = 0.01
    qz = np.array([0.0, 0.0, np.sin(theta/2), np.cos(theta/2)])
    R_seq = np.concatenate([R_id, quat_to_rotmat(qz[None, :])], axis=0)
    aoe, vecs = compute_aoe(R_seq, R_seq)
    print('AOE (identity):', aoe)
    res = compute_roe_intervals(R_seq, R_seq, [1])
    print('ROE delta=1 median:', res[1]['median'])
