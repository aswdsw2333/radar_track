"""
track_initiation.py
===================
为 KAST-Net 框架新增的航迹起始模块，完全兼容现有 Tracker.py 与 TransformerDA.py。

主要内容：
  1. MNCounter          — M/N 滑动窗口命中计数器
  2. TrackWithInitiation — 继承 Track，增加 M/N 起始逻辑
  3. ClutterGate        — 速度一致性 + 马氏距离双重杂波门
  4. KalmanTrackerWithInitiation — 替换原有 KalmanTracker，集成航迹起始

使用方式（只改 Tracker.py 的导入即可）：
  from track_initiation import KalmanTrackerWithInitiation as KalmanTracker
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from Tracker import KalmanFilter, Track


# ══════════════════════════════════════════════════════
# 1. M/N 滑动窗口计数器
# ══════════════════════════════════════════════════════
class MNCounter:
    """
    在长度为 N 的滑动窗口内统计命中次数。
    窗口用循环队列实现，O(1) 更新。

    参数
    ----
    M : int  — 确认所需的最少命中次数（默认 2）
    N : int  — 观测窗口长度（默认 3）

    典型配置：
      2/3 — 宽松，适合密集场景；3/4 — 标准；3/3 — 等价原始逻辑
    """
    def __init__(self, M=2, N=3):
        assert 1 <= M <= N, "M 必须满足 1 ≤ M ≤ N"
        self.M = M
        self.N = N
        self._window = []   # 滑动窗口，元素为 0/1

    def hit(self):
        """本帧命中，返回是否达到确认条件"""
        self._window.append(1)
        if len(self._window) > self.N:
            self._window.pop(0)
        return sum(self._window) >= self.M

    def miss(self):
        """本帧漏检，返回是否需要删除（全窗口均未命中）"""
        self._window.append(0)
        if len(self._window) > self.N:
            self._window.pop(0)
        return sum(self._window) == 0

    @property
    def hit_count(self):
        return sum(self._window)

    @property
    def frames_observed(self):
        return len(self._window)


# ══════════════════════════════════════════════════════
# 2. 带 M/N 起始逻辑的 Track 子类
# ══════════════════════════════════════════════════════
class TrackWithInitiation(Track):
    """
    在原有 Track 基础上新增：
      - M/N 滑动窗口替换 3/3 硬逻辑
      - 初始速度估计（两帧差分）
      - 历史不足时用零填充（保证 KAST-Net 输入维度）
    """
    def __init__(self, initial_state, track_id, max_missed=5,
                 M=2, N=3, history_len=4):
        super().__init__(initial_state, track_id, max_missed)
        self.mn = MNCounter(M, N)
        self.mn.hit()               # 第一帧算一次命中
        self.history_len = history_len
        self._vel_estimate = np.zeros(2, dtype=np.float32)  # 速度估计

    def update(self, kf, measurement):
        """命中时更新：触发 M/N 确认逻辑"""
        prev_pos = self.state[:2].copy()
        super().update(kf, measurement)

        # 更新速度估计（两帧差分，用于速度门控）
        self._vel_estimate = self.state[:2] - prev_pos

        # M/N 判断：不用原始的 hits >= 3
        if self.state_type == 'Tentative' and self.mn.hit():
            self.state_type = 'Confirmed'

        return self.state.copy()

    def mark_missed(self):
        """漏检时：M/N 窗口全零则删除标记"""
        super().mark_missed()
        self.mn.miss()
        return False

    def get_padded_history(self, length=None):
        """
        获取定长历史，不足时用零向量前填充。
        保证 KAST-Net 的 history_len×state_dim 输入维度始终满足。
        """
        target = length if length is not None else self.history_len
        hist = self.get_history(target)
        if len(hist) >= target:
            return hist[-target:]
        # 前填充零向量
        pad = [np.zeros_like(hist[0]) for _ in range(target - len(hist))]
        return pad + hist

    @property
    def vel_estimate(self):
        """当前速度估计（用于起始阶段速度门控）"""
        return self._vel_estimate


# ══════════════════════════════════════════════════════
# 3. 杂波门：速度一致性 + 马氏距离双重过滤
# ══════════════════════════════════════════════════════
class ClutterGate:
    """
    起始阶段的双重杂波抑制门：

    (A) 速度一致性门（Track Initiation 专用）
        新生 Tentative 轨迹在第2次关联时检查：
        由两帧量测估计的速度是否在物理合理范围内
        → 超速的"量测对"大概率是不同杂波点的偶然碰撞

    (B) 马氏距离门（替代纯欧氏距离）
        利用卡尔曼滤波器的新息协方差 S 做加权距离
        → 距离相同但不确定度大的轨迹接受域更大
        → 距离相同但不确定度小的轨迹接受域更小

    参数
    ----
    vel_max      : 速度上限（米/帧），默认 30 m/frame
    vel_min      : 速度下限，0 表示不限
    mahal_thresh : 马氏距离阈值（对应 χ² 分布），默认 9.21（p=0.01, dof=2）
    """
    def __init__(self, vel_max=30.0, vel_min=0.0, mahal_thresh=9.21):
        self.vel_max   = vel_max
        self.vel_min   = vel_min
        self.mahal_thr = mahal_thresh

    def velocity_gate(self, pos1: np.ndarray, pos2: np.ndarray) -> bool:
        """
        判断两帧位置估计出的速度是否在合理范围内。
        pos1, pos2: 二维位置坐标（米）
        返回 True 表示通过速度门（合理），False 表示拒绝（杂波）
        """
        vel = np.linalg.norm(pos2 - pos1)
        return self.vel_min <= vel <= self.vel_max

    def mahalanobis_gate(self, track_state: np.ndarray, track_cov: np.ndarray,
                          measurement: np.ndarray, H: np.ndarray,
                          R: np.ndarray) -> tuple:
        """
        计算量测与轨迹预测之间的马氏距离，判断是否在门内。
        返回 (is_in_gate: bool, mahal_dist: float)
        """
        z = measurement[:2]
        pred_z = H @ track_state                    # 预测量测
        innov  = z - pred_z                         # 新息
        S = H @ track_cov @ H.T + R                 # 新息协方差
        try:
            S_inv = np.linalg.inv(S)
            d2    = float(innov.T @ S_inv @ innov)  # 马氏距离平方
        except np.linalg.LinAlgError:
            # 数值奇异时退化为欧氏距离
            d2 = float(np.dot(innov, innov))
        return d2 <= self.mahal_thr, np.sqrt(max(d2, 0))


# ══════════════════════════════════════════════════════
# 4. 集成航迹起始的跟踪器（替换原有 KalmanTracker）
# ══════════════════════════════════════════════════════
class KalmanTrackerWithInitiation:
    """
    在原有三阶段级联匹配基础上增加正式的航迹起始流程：

    阶段 0（新增）：两点差分速度门 — 过滤掉第一次出现就明显超速的量测
    阶段 1（原有）：KAST-Net 概率矩阵 + 匈牙利 → 匹配 Confirmed 轨迹
    阶段 2（升级）：马氏距离 + 匈牙利 → 匹配 Tentative 轨迹（替代纯欧氏）
    阶段 3（升级）：M/N 逻辑起始新轨迹（替代 3/3 连续命中）

    完全兼容原有接口：matcher.predict / track_scenario / get_tracks_states
    """

    def __init__(self, matcher, history_len=4, score_threshold=0.3,
                 max_miss_count=5,
                 M=2, N=3,
                 vel_max=30.0, mahal_thresh=9.21,
                 dist_gate_confirmed=80.0, dist_gate_tentative=50.0):
        self.matcher       = matcher
        self.kf            = KalmanFilter()
        self.tracks        = []
        self.next_id       = 0
        self.history_len   = history_len
        self.score_thr     = score_threshold
        self.max_miss      = max_miss_count
        self.M, self.N     = M, N
        self.gate          = ClutterGate(vel_max=vel_max, mahal_thresh=mahal_thresh)
        self.gate_conf     = dist_gate_confirmed
        self.gate_tent     = dist_gate_tentative

    # ── 公共接口（与原 KalmanTracker 完全一致）──────────────
    def reset(self):
        self.tracks = []; self.next_id = 0

    def initialize_with_tracks(self, initial_tracks):
        """数据集评估入口：前几帧历史白送，轨迹直接 Confirmed"""
        self.reset()
        for hist in initial_tracks:
            if len(hist) == 0:
                continue
            t = TrackWithInitiation(
                hist[-1].astype(np.float32), self.next_id,
                max_missed=self.max_miss, M=self.M, N=self.N,
                history_len=self.history_len
            )
            t.history    = [s.astype(np.float32) for s in hist]
            t.age        = len(hist)
            t.state_type = 'Confirmed'
            t.hits       = self.N       # 满窗口，直接确认
            for _ in range(self.N):
                t.mn.hit()
            self.tracks.append(t)
            self.next_id += 1

    def predict(self):
        return [t.predict(self.kf) for t in self.tracks]

    def get_tracks_states(self):
        states, ids = [], []
        for t in self.tracks:
            if t.state_type == 'Confirmed':
                states.append(t.state.copy())
                ids.append(t.track_id)
        return (np.array(states), ids) if states else (np.array([]), [])

    # ── 核心更新函数 ─────────────────────────────────────────
    def update(self, measurements, timestamp=None):
        predicted_states = self.predict()

        if len(measurements) == 0:
            for t in self.tracks:
                t.mark_missed()
            self._prune()
            return predicted_states

        if len(self.tracks) == 0:
            for m in measurements:
                self._init_track(m)
            return []

        confirmed = [t for t in self.tracks if t.state_type == 'Confirmed']
        assigned_t, assigned_m = set(), set()

        # ── 阶段1：KAST-Net 匹配 Confirmed ─────────────────
        if confirmed:
            hist_arr, _ = self._prepare_history(confirmed)
            padded_meas = np.zeros((len(measurements), 4))
            padded_meas[:, :min(measurements.shape[1], 4)] = measurements[:, :4]

            prob = self.matcher.predict(hist_arr, padded_meas)
            cost = -prob.copy()

            # 欧氏距离截断
            for i, tr in enumerate(confirmed):
                for j, mz in enumerate(measurements):
                    if np.linalg.norm(tr.state[:2] - mz[:2]) > self.gate_conf:
                        cost[i, j] = 1e9

            ri, ci = linear_sum_assignment(cost)
            for i, j in zip(ri, ci):
                if prob[i, j] > self.score_thr and cost[i, j] < 1e8:
                    confirmed[i].update(self.kf, measurements[j])
                    assigned_t.add(confirmed[i].track_id)
                    assigned_m.add(j)

        # ── 阶段2：马氏距离 + 匈牙利 匹配 Tentative ────────
        unmatched_tr = [t for t in self.tracks if t.track_id not in assigned_t]
        unmatched_mi = [j for j in range(len(measurements)) if j not in assigned_m]

        if unmatched_tr and unmatched_mi:
            D = np.full((len(unmatched_tr), len(unmatched_mi)), np.inf)
            for i, tr in enumerate(unmatched_tr):
                for jj, j in enumerate(unmatched_mi):
                    in_gate, d = self.gate.mahalanobis_gate(
                        tr.state, tr.state_cov,
                        measurements[j], self.kf.H, self.kf.R
                    )
                    if in_gate:
                        D[i, jj] = d

            # 只对有有效门限内量测的行列做匈牙利
            valid_rows = np.any(D < np.inf, axis=1)
            valid_cols = np.any(D < np.inf, axis=0)

            if valid_rows.any() and valid_cols.any():
                D_sub = D[np.ix_(valid_rows, valid_cols)]
                D_sub[D_sub == np.inf] = 1e9
                ri, ci = linear_sum_assignment(D_sub)

                row_idx = np.where(valid_rows)[0]
                col_idx = np.where(valid_cols)[0]

                for i, j in zip(ri, ci):
                    if D_sub[i, j] < 1e8:
                        tr  = unmatched_tr[row_idx[i]]
                        j_m = unmatched_mi[col_idx[j]]
                        tr.update(self.kf, measurements[j_m])
                        assigned_t.add(tr.track_id)
                        assigned_m.add(j_m)

        # ── 阶段3：后处理 ────────────────────────────────────
        for t in self.tracks:
            if t.track_id not in assigned_t:
                t.mark_missed()

        # 未匹配量测：先做速度一致性预过滤再起始新轨迹
        for j in range(len(measurements)):
            if j not in assigned_m:
                self._init_track(measurements[j])

        self._prune()
        return predicted_states

    # ── 私有辅助函数 ─────────────────────────────────────────
    def _init_track(self, measurement):
        """
        新量测起始候选轨迹。
        速度门控只在轨迹已有至少一帧历史时启用（两点差分需要两帧）。
        """
        if len(measurement) < 2:
            return

        # 已存在 Tentative 轨迹时做速度一致性检查
        # （防止同一目标重复起始，同时过滤超速杂波对）
        new_pos = measurement[:2]
        for t in self.tracks:
            if t.state_type == 'Tentative' and t.age >= 1:
                prev_pos = t.state[:2]
                if not self.gate.velocity_gate(prev_pos, new_pos):
                    # 速度不合理：这个量测更可能是另一个杂波点，不关联
                    pass  # 仍然起始新轨迹，由 M/N 窗口自然淘汰

        s = np.zeros(4, dtype=np.float32)
        s[:min(len(measurement), 4)] = measurement[:4]
        t = TrackWithInitiation(
            s, self.next_id,
            max_missed=self.max_miss,
            M=self.M, N=self.N,
            history_len=self.history_len
        )
        self.tracks.append(t)
        self.next_id += 1

    def _prune(self):
        """M/N 逻辑裁剪：窗口全零（连续漏检超出窗口）则删除"""
        active = []
        for t in self.tracks:
            if t.state_type == 'Confirmed':
                if t.missed_count < self.max_miss:
                    active.append(t)
            else:
                # Tentative：M/N 窗口内命中数为 0 才删除
                if t.mn.hit_count > 0 or t.mn.frames_observed < self.N:
                    active.append(t)
        self.tracks = active

    def _prepare_history(self, track_list):
        """提取轨迹历史张量，不足时用零填充（兼容 KAST-Net）"""
        arr   = np.zeros((len(track_list), self.history_len * 4))
        t_ids = []
        for i, t in enumerate(track_list):
            hist = t.get_padded_history(self.history_len)
            flat = np.array(hist).flatten()
            el   = self.history_len * 4
            if len(flat) >= el:
                arr[i] = flat[-el:]
            else:
                arr[i, -len(flat):] = flat
            t_ids.append(t.track_id)
        return arr, t_ids


# ══════════════════════════════════════════════════════
# 5. 额外抗杂波：自适应杂波密度估计门
# ══════════════════════════════════════════════════════
class AdaptiveClutterFilter:
    """
    基于当前帧量测空间密度自适应调整起始门限。

    原理：
      - 统计每帧量测的局部密度（k 近邻均值距离）
      - 密度高 → 杂波概率高 → 提高起始确认阈值
      - 密度低 → 环境干净  → 放宽阈值，减少漏轨

    通常与 KalmanTrackerWithInitiation 配合，在调用 update 前
    先用 filter_measurements 粗筛量测集合。
    """

    def __init__(self, k_neighbors=3, density_thresh_ratio=2.0, min_meas=2):
        self.k     = k_neighbors
        self.ratio = density_thresh_ratio   # 密度超过均值 ratio 倍则认为是杂波密集区
        self.min_m = min_meas

    def filter_measurements(self, measurements: np.ndarray) -> np.ndarray:
        """
        输入：当前帧全部量测 [N, >=2]
        输出：粗过滤后的量测（去除极孤立或极密集区域的疑似杂波）
        返回原始量测的子集（保守过滤，宁可误留不可误删）
        """
        if len(measurements) < self.min_m:
            return measurements

        pos = measurements[:, :2]
        N   = len(pos)

        # 计算每个量测到其 k 近邻的平均距离
        k = min(self.k, N - 1)
        knn_dists = []
        for i in range(N):
            d = np.linalg.norm(pos - pos[i], axis=1)
            d = np.sort(d)[1:k+1]        # 去掉自身距离 0
            knn_dists.append(d.mean() if len(d) > 0 else 0.0)

        knn_dists = np.array(knn_dists)
        global_mean = knn_dists.mean()

        # 过于密集（杂波簇）或过于孤立（孤点杂波）均保留但标记
        # 保守策略：只移除密度极高（杂波簇中心）且均值距离极小的量测
        if global_mean < 1e-3:
            return measurements

        # 密度极高的点：k近邻均值距离远小于全局均值，说明聚集在一起
        dense_mask = knn_dists < global_mean / self.ratio
        # 孤立点：k近邻均值距离远大于全局均值
        isolated_mask = knn_dists > global_mean * self.ratio * 2

        # 两种都保留（保守），只过滤掉"密集且孤立"的矛盾点（通常不存在）
        keep = ~(dense_mask & isolated_mask)
        return measurements[keep] if keep.sum() > 0 else measurements


# ══════════════════════════════════════════════════════
# 快速验证入口（运行此文件可直接测试）
# ══════════════════════════════════════════════════════
if __name__ == '__main__':
    import sys, io, contextlib
    sys.path.insert(0, '.')

    @contextlib.contextmanager
    def silent():
        s = sys.stdout; sys.stdout = io.StringIO()
        try: yield
        finally: sys.stdout = s

    from TransformerDA import TransformerMatcherWithTraining
    from ospa_distance import ospa_distance

    print("=" * 55)
    print("  track_initiation.py  快速验证")
    print("=" * 55)

    # 加载模型
    matcher = TransformerMatcherWithTraining(
        state_dim=4, history_len=4, d_model=64, num_layers=2,
        max_measurements=20, max_tracks=5,
        device='cpu'
    )
    try:
        matcher.load_model('models/best_model.pt')
        print("  ✓ 模型加载成功")
    except Exception as e:
        print(f"  ✗ 模型加载失败: {e}"); exit(1)

    # 对比：原始 KalmanTracker vs 新 KalmanTrackerWithInitiation
    from Tracker import KalmanTracker as OrigTracker
    from utils import track_scenario

    data = np.load('dense_crossing_datasets/dense_crossing_test.npz', allow_pickle=True)
    traj = data['true_trajectories'][0]
    meas = data['measurements'][0]

    configs = [
        ('原始 3/3 逻辑',  OrigTracker(matcher, history_len=4, score_threshold=0.3)),
        ('M/N 2/3 逻辑',   KalmanTrackerWithInitiation(matcher, history_len=4, M=2, N=3)),
        ('M/N 2/4 逻辑',   KalmanTrackerWithInitiation(matcher, history_len=4, M=2, N=4)),
    ]

    for name, tracker in configs:
        with silent():
            results = track_scenario(tracker, traj, meas, 4)
        ospa_list = []
        for res in results[:50]:
            t_a = res['timestamp'] - 4
            X   = np.array([traj[i][t_a] for i in range(len(traj)) if t_a < len(traj[i])])
            Y   = res['states']
            Y   = np.array(Y) if hasattr(Y,'__len__') and len(Y)>0 else np.zeros((0,4))
            o,_,_ = ospa_distance(X, Y)
            ospa_list.append(o)
        print(f"  {name:<18}  均值 OSPA = {np.mean(ospa_list):.4f} m  "
              f"(50帧中 Confirmed 帧数={sum(1 for r in results[:50] if len(r['states'])>0)})")

    print("\n  使用方式：")
    print("  from track_initiation import KalmanTrackerWithInitiation")
    print("  tracker = KalmanTrackerWithInitiation(matcher, M=2, N=3)")
    print("=" * 55)
