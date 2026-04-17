import numpy as np
from scipy.optimize import linear_sum_assignment


class KalmanFilter:
    """标准卡尔曼滤波器"""

    def __init__(self, dt=1.0, process_noise_std=2.0, measurement_noise_std=5.0):
        self.dt = dt
        self.F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]])
        self.Q = np.eye(4) * (process_noise_std ** 2)
        self.Q[0, 0] = self.Q[1, 1] = (process_noise_std * dt) ** 2
        self.H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
        self.R = np.eye(2) * (measurement_noise_std ** 2)

    def predict(self, x, P):
        return self.F @ x, self.F @ P @ self.F.T + self.Q

    def update(self, x_pred, P_pred, z):
        if len(z) > 2: z = z[:2]
        S = self.H @ P_pred @ self.H.T + self.R
        K = P_pred @ self.H.T @ np.linalg.inv(S)
        y = z - self.H @ x_pred
        return x_pred + K @ y, (np.eye(4) - K @ self.H) @ P_pred


class Track:
    """增加生命周期管理的轨迹对象"""

    def __init__(self, initial_state, track_id, max_missed=5):
        self.state = np.array(initial_state).astype(np.float32)
        self.state_cov = np.eye(4) * 100.0
        self.track_id = track_id

        self.state_type = 'Tentative'  # 'Tentative' (试探) 或 'Confirmed' (确认)
        self.hits = 1
        self.missed_count = 0
        self.max_missed = max_missed

        self.history = [self.state.copy()]
        self.age = 1

    def predict(self, kf):
        self.state, self.state_cov = kf.predict(self.state, self.state_cov)
        return self.state.copy()

    def update(self, kf, measurement):
        self.state, self.state_cov = kf.update(self.state, self.state_cov, measurement)
        self.history.append(self.state.copy())

        self.hits += 1
        self.missed_count = 0
        self.age += 1

        # 试探期轨迹连续匹配3次，晋升为确认轨迹
        if self.state_type == 'Tentative' and self.hits >= 3:
            self.state_type = 'Confirmed'

        return self.state.copy()

    def mark_missed(self):
        """标记漏检，并返回是否彻底死亡"""
        self.missed_count += 1
        self.hits = 0
        self.history.append(self.state.copy())
        self.age += 1
        return False

    def get_history(self, length=None):
        if length is not None and length < len(self.history):
            return self.history[-length:]
        return self.history.copy()


class KalmanTracker:
    """引入级联匹配 (Cascade Matching) 的跟踪器"""

    def __init__(self, matcher, history_len=4, score_threshold=0.3, max_miss_count=5,
                 dist_gate_conf=80.0, dist_gate_tent=50.0, min_birth_dist=30.0):
        self.matcher = matcher
        self.kalman_filter = KalmanFilter()
        self.tracks = []
        self.next_track_id = 0
        self.history_len = history_len
        self.score_threshold = score_threshold
        self.max_miss_count = max_miss_count
        # 可配置的门限参数（原本硬编码）
        self.dist_gate_conf = dist_gate_conf    # 阶段1距离门
        self.dist_gate_tent = dist_gate_tent    # 阶段2距离门
        self.min_birth_dist = min_birth_dist    # ★ 新轨迹与已有轨迹的最小距离

    def reset(self):
        self.tracks = []
        self.next_track_id = 0

    def initialize_with_tracks(self, initial_tracks):
        self.reset()
        for track_history in initial_tracks:
            if len(track_history) > 0:
                latest_state = track_history[-1].astype(np.float32)
                track = Track(latest_state, track_id=self.next_track_id, max_missed=self.max_miss_count)
                track.history = [state.astype(np.float32) for state in track_history]
                track.age = len(track.history)
                track.state_type = 'Confirmed'  # 开局自带历史的直接确认
                track.hits = 3
                self.tracks.append(track)
                self.next_track_id += 1

    def predict(self):
        return [track.predict(self.kalman_filter) for track in self.tracks]

    def update(self, measurements, timestamp=None):
        predicted_states = self.predict()

        if len(measurements) == 0:
            for track in self.tracks: track.mark_missed()
            self._handle_missing_detections()
            return predicted_states

        if len(self.tracks) == 0:
            for meas in measurements:
                self._initialize_new_track(meas)
            return []

        # 分离出 Confirmed 和 Tentative 轨迹
        confirmed_tracks = [t for t in self.tracks if t.state_type == 'Confirmed']

        assigned_tracks = set()
        assigned_measurements = set()

        # =======================================================
        # 阶段 1：使用 Transformer 匹配 Confirmed 轨迹
        # =======================================================
        if len(confirmed_tracks) > 0:
            tracks_tensor, _ = self._prepare_tracks_history(confirmed_tracks)
            padded_meas = np.zeros((len(measurements), 4))
            padded_meas[:, :measurements.shape[1]] = measurements

            prob_matrix = self.matcher.predict(tracks_tensor, padded_meas)
            cost_matrix = -prob_matrix

            # 距离截断
            for i, track in enumerate(confirmed_tracks):
                for j, meas in enumerate(measurements):
                    if np.linalg.norm(track.state[:2] - meas[:2]) > self.dist_gate_conf:
                        cost_matrix[i, j] = 1e9

            row_ind, col_ind = linear_sum_assignment(cost_matrix)

            for i, j in zip(row_ind, col_ind):
                if prob_matrix[i, j] > self.score_threshold and cost_matrix[i, j] < 1e8:
                    confirmed_tracks[i].update(self.kalman_filter, measurements[j])
                    assigned_tracks.add(confirmed_tracks[i].track_id)
                    assigned_measurements.add(j)

        # =======================================================
        # 阶段 2：使用空间距离兜底匹配 Tentative 轨迹和漏网之鱼
        # =======================================================
        unmatched_tracks = [t for t in self.tracks if t.track_id not in assigned_tracks]
        unmatched_meas_indices = [j for j in range(len(measurements)) if j not in assigned_measurements]

        if len(unmatched_tracks) > 0 and len(unmatched_meas_indices) > 0:
            dist_matrix = np.zeros((len(unmatched_tracks), len(unmatched_meas_indices)))

            # ★ 修复：距离门前置，门外代价直接设为极大值
            for i, track in enumerate(unmatched_tracks):
                for j, m_idx in enumerate(unmatched_meas_indices):
                    d = np.linalg.norm(track.state[:2] - measurements[m_idx][:2])
                    dist_matrix[i, j] = d if d < self.dist_gate_tent else 1e9

            row_ind, col_ind = linear_sum_assignment(dist_matrix)

            for i, j in zip(row_ind, col_ind):
                # 现在只需检查 < 1e8（排除门外）
                if dist_matrix[i, j] < 1e8:
                    m_idx = unmatched_meas_indices[j]
                    unmatched_tracks[i].update(self.kalman_filter, measurements[m_idx])
                    assigned_tracks.add(unmatched_tracks[i].track_id)
                    assigned_measurements.add(m_idx)

        # =======================================================
        # 阶段 3：后处理 (标记漏检与创建新轨迹)
        # =======================================================
        for track in self.tracks:
            if track.track_id not in assigned_tracks:
                track.mark_missed()

        # ★ 修复：阶段3起始新轨迹前加距离门控，避免每帧创造大量幽灵轨迹
        for j in range(len(measurements)):
            if j not in assigned_measurements:
                m_pos = measurements[j][:2]
                # 检查与已有所有轨迹的最近距离
                if len(self.tracks) > 0:
                    min_d = min(np.linalg.norm(t.state[:2] - m_pos) for t in self.tracks)
                    if min_d < self.min_birth_dist:
                        continue   # 离已有轨迹太近，认为是杂波，不起始
                self._initialize_new_track(measurements[j])

        self._handle_missing_detections()
        return predicted_states

    def _prepare_tracks_history(self, track_list):
        """仅提取给定轨迹列表的历史"""
        tracks_tensor = np.zeros((len(track_list), self.history_len * 4))
        track_ids = []
        for i, track in enumerate(track_list):
            track_history = track.get_history(self.history_len)
            flat_history = np.array(track_history).flatten()
            expected_length = self.history_len * 4

            if len(flat_history) > expected_length:
                flat_history = flat_history[-expected_length:]
            elif len(flat_history) < expected_length:
                padded_history = np.zeros(expected_length)
                padded_history[-len(flat_history):] = flat_history
                flat_history = padded_history

            tracks_tensor[i, :] = flat_history
            track_ids.append(track.track_id)

        return tracks_tensor, track_ids

    def _handle_missing_detections(self):
        """放宽试探轨迹的生存期，给它一帧免死金牌"""
        active_tracks = []
        for track in self.tracks:
            if track.state_type == 'Confirmed' and track.missed_count < self.max_miss_count:
                active_tracks.append(track)
            elif track.state_type == 'Tentative' and track.missed_count < 2:  # 容忍 1 帧漏检！
                active_tracks.append(track)
        self.tracks = active_tracks

    def _initialize_new_track(self, measurement):
        if len(measurement) >= 2:
            initial_state = np.zeros(4, dtype=np.float32)
            initial_state[:min(len(measurement), 4)] = measurement[:4]
            new_track = Track(initial_state, self.next_track_id, self.max_miss_count)
            self.tracks.append(new_track)
            self.next_track_id += 1

    def get_tracks_states(self):
        """只输出确信目标，屏蔽杂波"""
        states, track_ids = [], []
        for track in self.tracks:
            if track.state_type == 'Confirmed':
                states.append(track.state.copy())
                track_ids.append(track.track_id)
        return (np.array(states), track_ids) if states else (np.array([]), [])