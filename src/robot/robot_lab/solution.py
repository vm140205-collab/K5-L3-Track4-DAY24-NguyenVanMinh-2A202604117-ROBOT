"""Lời giải hợp nhất cảm biến và dự đoán trong mô phỏng 2D.

Đơn vị: mét, giây, radian. Mỗi thân hàm trong khối TODO được thay bằng
``NotImplementedError`` khi tạo bản học viên; các hàm vẫn nhập được độc lập.
"""
from __future__ import annotations

import numpy as np

from .world import hungarian_numpy, odom_cov, wrap

__all__ = [
    "ekf_predict", "beacon_update", "nis_statistic", "nees_statistic", "fuse_gyro",
    "interpolate_pose", "estimate_time_offset", "gate_and_associate", "predict_cv",
    "estimate_turn_rate", "predict_ctrv", "predict_static", "prediction_metrics",
    "innovation_whiteness", "cusum", "diagnose", "ci_heading", "retrodict", "cusum_delay",
]


def ekf_predict(x, P, ds, dtheta, cov=None):
    """Dự đoán pose Euler: tịnh tiến theo hướng đầu bước, sau đó quay.

    ``cov`` là hiệp phương sai 2×2 của (Δs, Δθ); mặc định dùng mô hình
    phương sai tăng theo quãng đường và góc quay trong ``world.odom_cov``.
    Trả pose và hiệp phương sai mới, không thay đổi đầu vào.
    """
    # BEGIN TODO 1
    c, s = np.cos(x[2]), np.sin(x[2])
    pose = x + np.array([ds * c, ds * s, dtheta])
    pose[2] = wrap(pose[2])
    F = np.array([[1, 0, -ds * s], [0, 1, ds * c], [0, 0, 1]])
    G = np.array([[c, 0], [s, 0], [0, 1]])
    Q = odom_cov(ds, dtheta) if cov is None else cov
    predicted_cov = F @ P @ F.T + G @ Q @ G.T
    return pose, (predicted_cov + predicted_cov.T) / 2
    # END TODO 1


def beacon_update(x, P, z, beacon, R):
    """Cập nhật range–bearing tới beacon, wrap innovation và dùng dạng Joseph.

    Trả ``(x_mới, P_mới, innovation, S)``; không thực hiện gating để NIS
    còn phản ánh cả các innovation lớn. Beacon trùng pose không có bearing.
    """
    # BEGIN TODO 2
    dx, dy = np.asarray(beacon) - x[:2]
    r = np.hypot(dx, dy)
    if r == 0:
        raise ValueError("Không xác định được bearing khi beacon trùng pose")
    H = np.array([[-dx / r, -dy / r, 0], [dy / r**2, -dx / r**2, -1]])
    innovation = z - np.array([r, np.arctan2(dy, dx) - x[2]])
    innovation[1] = wrap(innovation[1])
    S = H @ P @ H.T + R
    K = np.linalg.solve(S, H @ P).T
    pose = x + K @ innovation
    pose[2] = wrap(pose[2])
    A = np.eye(3) - K @ H
    updated_cov = A @ P @ A.T + K @ R @ K.T
    return pose, (updated_cov + updated_cov.T) / 2, innovation, S
    # END TODO 2


def nis_statistic(nu, S):
    """Tính νᵀS⁻¹ν; bearing của innovation đã được wrap ở bước cập nhật."""
    # BEGIN TODO 2
    return float(np.asarray(nu) @ np.linalg.solve(S, nu))
    # END TODO 2


def nees_statistic(error, P):
    """Tính NEES pose ba chiều sau khi đưa sai số hướng về [−π, π)."""
    # BEGIN TODO 2
    e = np.array(error, dtype=float, copy=True)
    e[2] = wrap(e[2])
    return nis_statistic(e, P)
    # END TODO 2


def fuse_gyro(odom, gyro, use_gyro=True):
    """Giữ Δs bánh xe, tích phân gyro nội suy trên mỗi khoảng [t−dt, t].

    Tích phân hình thang dùng các mẫu ở trong khoảng và hai đầu nội suy.
    Phương sai được truyền qua trọng số của chính các mẫu gyro độc lập,
    kể cả khi hai đầu dùng chung một mẫu. ``use_gyro=False`` sao chép odometry.
    """
    # BEGIN TODO 3
    out = [{**o, 'cov': np.array(o['cov'], dtype=float, copy=True)} for o in odom]
    if not use_gyro:
        return out
    stamps, rates = np.asarray(gyro['t']), np.asarray(gyro['rate'])
    variance = np.broadcast_to(gyro['variance'], stamps.shape)
    for o in out:
        start, end = o['t'] - o['dt'], o['t']
        first = np.searchsorted(stamps, start, side='right')
        last = np.searchsorted(stamps, end)
        knots = np.r_[start, stamps[first:last], end]
        dt = np.diff(knots) / 2
        weights = np.r_[dt, 0.] + np.r_[0., dt]
        # Map quadrature weights to the original, independent rate samples.
        lower = max(0, first - 1)
        upper = min(last + 1, len(stamps))
        local = stamps[lower:upper]
        w = np.zeros(len(local))
        for t, weight in zip(knots, weights):
            j = np.searchsorted(local, t)
            if j == 0 or j == len(local):
                w[min(j, len(local) - 1)] += weight
            else:
                alpha = (t - local[j - 1]) / (local[j] - local[j - 1])
                w[j - 1] += weight * (1 - alpha)
                w[j] += weight * alpha
        o['dtheta'] = float(w @ rates[lower:upper])
        o['cov'][0, 1] = o['cov'][1, 0] = 0.
        o['cov'][1, 1] = (w**2) @ variance[lower:upper]
    return out
    # END TODO 3


def interpolate_pose(times, poses, t, nearest=False):
    """Nội suy vị trí tuyến tính, hướng theo cung ngắn; kẹp ngoài miền.

    ``nearest=True`` chọn mẫu gần nhất; khi bằng nhau chọn mẫu trước.
    """
    # BEGIN TODO 4
    times, poses = np.asarray(times), np.asarray(poses)
    j = np.searchsorted(times, t)
    if j == 0 or j == len(times):
        return poses[min(j, len(times) - 1)].copy()
    a, b = poses[j - 1], poses[j]
    left, right = t - times[j - 1], times[j] - t
    if nearest:
        return (a if left <= right else b).copy()
    fraction = left / (left + right)
    pose = (1 - fraction) * a + fraction * b
    pose[2] = wrap(a[2] + fraction * wrap(b[2] - a[2]))
    return pose
    # END TODO 4


def estimate_time_offset(data, taus=None):
    """Quét τ từ 0 đến 200 ms, trừ τ khỏi timestamp LiDAR và chấm NIS.

    Chỉ dùng odometry, beacon đã biết và số đo trước giây 18 của lượt 60 s,
    trước cửa sổ lỗi giữa lượt chạy và gồm lượt rẽ đầu để nhận dạng offset.
    Mỗi ứng viên chạy lại EKF tại thời điểm scan,
    chọn NIS trung bình nhỏ nhất (không gating). NIS/dof gần 1 dùng để
    kiểm nhất quán; chọn theo khoảng cách tới 1 có thể chọn sai offset khi
    nhiễu hữu hạn làm mọi ứng viên có NIS/dof dưới 1. Khác cách chọn
    «bản đồ sắc nét nhất» của ``time_offset.py`` đếm ô bị chiếm, cách này
    cần beacon và mô hình hiệp phương sai nhưng không cần dựng bản đồ.
    Không đọc ground truth, nhãn lỗi hoặc offset ẩn.
    """
    # BEGIN TODO 4
    from .experiments import localize

    candidates = np.linspace(0., .2, 11) if taus is None else tuple(taus)
    if len(candidates) == 0:
        raise ValueError("Lưới offset rỗng")
    # Keep the same measurements for all candidates, with valid scan times.
    end = min(18., data['odom'][-1]['t']) if data['odom'] else 0.
    start = max(candidates)
    scans = [s for s in data['scans'] if start <= s['t'] <= end + min(candidates)]
    if not any(len(s['z']) for s in scans):
        return float(min(candidates))
    calibration = {**data, 'scans': scans, 'odom': [o for o in data['odom'] if o['t'] <= end]}

    def mean_nis(tau):
        out = localize(calibration, use_gyro=False, tau=tau)
        return out['nis'].mean() if out['nis'].size else np.inf

    return float(min(candidates, key=lambda tau: (mean_nis(tau), tau)))
    # END TODO 4


def gate_and_associate(cost, gate=9.21):
    """Ghép track–detection bằng chi bình phương rồi Hungarian.

    ``cost`` là NIS; chỉ giá trị hữu hạn, không âm và ≤ ``gate`` được ghép.
    Dummy riêng cho mỗi hàng giúp tối đa số cặp hợp lệ trước khi giảm chi phí.
    Trả danh sách cặp chỉ số và hai danh sách chưa ghép, kể cả ma trận rỗng.
    """
    # BEGIN TODO 5
    cost = np.asarray(cost, dtype=float)
    n, m = cost.shape
    valid = np.isfinite(cost) & (cost >= 0) & (cost <= gate)
    if not valid.any():
        return [], list(range(n)), list(range(m))
    scale = max(1., float(cost[valid].max()))
    dummy = min(n, m) + 1.
    real = np.where(valid, cost / scale, 2 * dummy)
    padding = np.full((n, n), 2 * dummy)
    np.fill_diagonal(padding, dummy)
    rows, cols = hungarian_numpy(np.hstack((real, padding)))
    pairs = sorted((int(i), int(j)) for i, j in zip(rows, cols) if j < m and valid[i, j])
    return pairs, sorted(set(range(n)) - {i for i, _ in pairs}), sorted(set(range(m)) - {j for _, j in pairs})
    # END TODO 5


def predict_cv(x4, times):
    """Dự đoán vị trí với trạng thái [x, y, vx, vy] và horizon tính bằng giây."""
    # BEGIN TODO 6
    x4 = np.asarray(x4, dtype=float)
    return x4[:2] + np.asarray(times, dtype=float)[:, None] * x4[2:]
    # END TODO 6


def estimate_turn_rate(history):
    """Ước lượng ω bằng hồi quy góc vận tốc đã unwrap của lịch sử track.

    Bỏ các mẫu đứng yên vì hướng của vận tốc gần không không xác định.
    """
    # BEGIN TODO 6
    if not len(history):
        return 0.
    recent = []
    for t, x in reversed(history):
        if t < history[-1][0] - 2.:
            break
        recent.append((t, x[2:]))
    times, velocity = zip(*reversed(recent))
    velocity = np.asarray(velocity)
    moving = np.linalg.norm(velocity, axis=1) >= .10
    if moving.sum() < 2:
        return 0.
    t = np.asarray(times, dtype=float)[moving]
    vx, vy = velocity[moving].T
    angle = np.unwrap(np.arctan2(vy, vx))
    t -= t.mean()
    spread = t @ t
    return float(t @ (angle - angle.mean()) / spread) if spread > 0 else 0.
    # END TODO 6


def predict_ctrv(x4, times, omega=0.0):
    """Dự đoán quay đều; giới hạn ω→0 liên tục với mô hình CV."""
    # BEGIN TODO 6
    x, y, vx, vy = x4
    t = np.asarray(times, dtype=float)
    half = omega * t / 2
    length = t * np.sinc(half / np.pi)
    c, s = np.cos(half), np.sin(half)
    return np.column_stack((x + length * (vx * c - vy * s),
                            y + length * (vx * s + vy * c)))
    # END TODO 6


def predict_static(x4, times):
    """Baseline giữ nguyên vị trí hiện tại ở mọi horizon."""
    # BEGIN TODO 6
    return np.tile(np.asarray(x4, dtype=float)[:2], (len(times), 1))
    # END TODO 6


def prediction_metrics(pred, gt, miss_threshold=0.5):
    """Trả ADE, FDE và miss theo sai số cuối quỹ đạo vượt ngưỡng mét.

    Chấp nhận một quỹ đạo N×2 hoặc một lô B×N×2; kết quả lấy trung bình lô.
    """
    # BEGIN TODO 6
    distance = np.linalg.norm(np.asarray(pred) - np.asarray(gt), axis=-1)
    endpoint = distance[..., -1]
    return {'ade': float(distance.mean()), 'fde': float(endpoint.mean()),
            'miss': float(np.mean(endpoint > miss_threshold))}
    # END TODO 6


def innovation_whiteness(nu, max_lag=20):
    """Tự tương quan chuẩn hoá sau trừ trung bình, không gồm lag 0.

    Với vector innovation, mỗi kênh được chuẩn hoá riêng rồi lấy trung bình
    tương quan. Dải tham chiếu ±1,96/√N; FAIL khi ít nhất 4/20 lag vượt dải.
    Chuỗi hằng có tương quan bằng 0. Đây là kiểm tra mô phỏng, không là chứng
    minh độc lập thống kê cho dữ liệu đã qua gating.
    """
    # BEGIN TODO 7
    values = np.asarray(nu, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    n = len(values)
    centered = values - values.mean(axis=0) if n else values
    energy = np.sum(centered**2, axis=0)
    corr = np.zeros(max_lag)
    for lag in range(1, min(n, max_lag + 1)):
        cross = np.sum(centered[:-lag] * centered[lag:], axis=0)
        corr[lag - 1] = np.divide(cross, energy, out=np.zeros_like(cross), where=energy > 0).mean()
    band = 1.96 / np.sqrt(max(n, 1))
    outside = int(np.count_nonzero(abs(corr) > band))
    return {'autocorrelation': corr, 'band': float(band), 'outside': outside,
            'fraction_outside': outside / max(1, max_lag), 'fail': outside >= 4}
    # END TODO 7


def cusum(scores, nu=0.5, h=4.5):
    """CUSUM một phía g←max(0,g+s−ν); báo động tại mọi mẫu g>h."""
    # BEGIN TODO 7
    g = np.empty(len(scores), dtype=float)
    total = 0.
    for i, score in enumerate(scores):
        total = max(0., total + score - nu)
        g[i] = total
    return {'g': g, 'alarms': g > h}
    # END TODO 7


def diagnose(diag, method="cusum", h=4.5, window=20, return_trace=False):
    """Phân loại lỗi từ residual quan sát, không đọc nhãn hoặc ground truth.

    Ước lượng mức nền bằng median/MAD trong 10 giây đầu (tối đa 1/3 lượt).
    NIS cửa sổ dùng NIS beacon hai bậc tự do để báo động, rồi dùng residual
    chuẩn hoá để định vị cảm biến. CUSUM tích luỹ từng kênh residual.
    Onset là thời điểm báo động, không phải thời điểm lỗi thật.
    ``return_trace=True`` thêm các lần chuyển từ không báo sang báo của
    từng kênh, phục vụ đếm sự kiện báo giả thay vì chỉ đếm báo đầu tiên.
    """
    # BEGIN TODO 7
    if method not in ('window', 'nis', 'cusum') or window < 1:
        raise ValueError("Phương pháp hoặc độ dài cửa sổ không hợp lệ")
    t = np.asarray(diag['t'], dtype=float)
    faults = ('wheel_slip', 'gyro_drift', 'lidar_jump')
    events = []
    if len(t) >= 2 and t[-1] > t[0]:
        calibration_end = t[0] + min(10., (t[-1] - t[0]) / 3)
        baseline = t <= calibration_end
        ready = ~baseline
        residual = np.column_stack([diag[k] for k in ('wheel_residual', 'gyro_residual', 'time_residual')])

        def rolling_mean(values, width):
            ends = np.arange(1, len(values) + 1)
            starts = np.maximum(0, ends - width)
            sums = np.r_[0., np.cumsum(values)]
            return (sums[ends] - sums[starts]) / (ends - starts)

        # Average the noisy rate residuals, not the single-scan timestamp jump.
        width = max(1, round(3. / np.median(np.diff(t))))
        smooth = np.column_stack((rolling_mean(residual[:, 0], width),
                                  rolling_mean(residual[:, 1], width), residual[:, 2]))
        settled = baseline & (np.arange(len(t)) >= width - 1)
        base = smooth[settled if settled.any() else baseline]
        center = np.median(base, axis=0)
        mad = np.median(np.abs(base - center), axis=0)
        # Floors in m/s, rad/s and s avoid division by a nearly silent baseline.
        scale = np.maximum(1.4826 * mad, [.015, .003, .005])
        scores = (smooth - center) / scale
        scores[:, 2] = abs(scores[:, 2])
        if method == 'cusum':
            active = np.column_stack([cusum(np.where(ready, values, 0.), nu=2.4, h=h)['alarms']
                                      for values in scores.T])
        else:
            nis = np.asarray(diag['nis'], dtype=float)
            alarm = ready & (np.arange(len(t)) >= window - 1) & (rolling_mean(nis, window) > h)
            rates = [abs(rolling_mean(residual[:, j] - center[j], window)) / scale[j] for j in range(2)]
            # Score a timestamp spike only by its excess over ordinary jitter.
            time_peaks = [max(0., scores[max(0, i - window + 1):i + 1, 2].max() - 3.)
                          for i in range(len(t))]
            strength = np.column_stack((*rates, time_peaks))
            active = alarm[:, None] & (strength.argmax(axis=1)[:, None] == np.arange(len(faults)))
        rises = active & ~np.vstack((np.zeros((1, len(faults)), dtype=bool), active[:-1]))
        events = [{'fault': faults[j], 'onset': float(t[i])} for i, j in zip(*np.nonzero(rises))]
    result = dict(events[0]) if events else {'fault': 'none', 'onset': None}
    if return_trace:
        result['events'] = events
    return result
    # END TODO 7


def ci_heading(theta_a, var_a, theta_b, var_b):
    """Covariance intersection hai heading có tương quan chưa biết.

    Tối thiểu phương sai CI vô hướng chọn nguồn chính xác hơn; khi phương
    sai bằng nhau chọn trọng số 1/2. Nội suy góc theo cung ngắn qua ±π.
    """
    # BEGIN BONUS
    if var_a < var_b:
        return float(wrap(theta_a)), float(var_a)
    if var_b < var_a:
        return float(wrap(theta_b)), float(var_b)
    return float(wrap(theta_a + .5 * wrap(theta_b - theta_a))), float(var_a)
    # END BONUS


def retrodict(x, P, z, H, R, F, Q):
    """Cập nhật số đo trễ của mô hình tuyến tính x_hiện=F x_cũ+w.

    Khôi phục moment cũ từ F,Q; dùng hiệp phương sai chéo F P_cũ Hᵀ
    để cập nhật trực tiếp trạng thái hiện tại. Cần F khả nghịch và P−Q PSD.
    """
    # BEGIN BONUS
    old_x = np.linalg.solve(F, x)
    left = np.linalg.solve(F, P - Q)
    old_P = np.linalg.solve(F, left.T).T
    old_P = (old_P + old_P.T) / 2
    cross = F @ old_P @ H.T
    S = H @ old_P @ H.T + R
    K = np.linalg.solve(S, cross.T).T
    current_cov = P - K @ cross.T
    return x + K @ (z - H @ old_x), (current_cov + current_cov.T) / 2
    # END BONUS


def cusum_delay(slopes, seed=0):
    """Đo độ trễ CUSUM trên mô phỏng residual chuẩn hoá trôi tuyến tính.

    Lỗi bắt đầu ở 10 s, lấy mẫu 10 Hz trong 120 s; dùng chung nhiễu cho
    các dốc để so sánh công bằng. Không phát hiện trả độ trễ vô cực.
    """
    # BEGIN BONUS
    t = np.arange(1200) / 10
    onset = 10.
    noise = np.random.default_rng(seed).normal(size=len(t))
    slopes = np.asarray(slopes, dtype=float)
    delay = []
    for slope in slopes:
        alarm = cusum(noise + slope * np.maximum(t - onset, 0))['alarms']
        hit = t[alarm & (t >= onset)]
        delay.append(hit[0] - onset if len(hit) else np.inf)
    return {'slopes': slopes, 'delay': np.asarray(delay)}
    # END BONUS
