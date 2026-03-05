import numpy as np
from scipy.optimize import linear_sum_assignment

from utils import linear_assignment_problem


class KalmanFilter:
    """卡尔曼滤波器，用于状态估计"""

    def __init__(self, dt=1.0, process_noise_std=2.0, measurement_noise_std=5.0):
        self.dt = dt
        self.process_noise_std = process_noise_std
        self.measurement_noise_std = measurement_noise_std

        # 状态转移矩阵 (匀速模型)
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])

        # 过程噪声协方差
        self.Q = np.eye(4) * (process_noise_std ** 2)
        self.Q[0, 0] = self.Q[1, 1] = (process_noise_std * dt) ** 2

        # 观测矩阵 (只能观察位置)
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])

        # 测量噪声协方差
        self.R = np.eye(2) * (measurement_noise_std ** 2)

    def predict(self, x, P):
        """
        预测步骤

        参数：
        x: 状态向量 [x, y, vx, vy]
        P: 状态协方差矩阵

        返回：
        x_pred: 预测状态
        P_pred: 预测协方差
        """
        x_pred = self.F @ x
        P_pred = self.F @ P @ self.F.T + self.Q

        return x_pred, P_pred

    def update(self, x_pred, P_pred, z):
        """
        更新步骤

        参数：
        x_pred: 预测状态
        P_pred: 预测协方差
        z: 测量值

        返回：
        x_updated: 更新后的状态
        P_updated: 更新后的协方差
        """
        # 如果测量包含速度信息，只取位置部分
        if len(z) > 2:
            z = z[:2]

        # 计算卡尔曼增益
        S = self.H @ P_pred @ self.H.T + self.R
        K = P_pred @ self.H.T @ np.linalg.inv(S)

        # 更新状态和协方差
        y = z - self.H @ x_pred  # 测量残差
        x_updated = x_pred + K @ y
        P_updated = (np.eye(4) - K @ self.H) @ P_pred

        return x_updated, P_updated


class Track:
    """跟踪对象，表示单个轨迹"""

    def __init__(self, initial_state, track_id, max_missed=5):
        self.state = np.array(initial_state).astype(np.float32)
        self.state_cov = np.eye(4) * 100.0  # 初始协方差较大
        self.track_id = track_id
        self.max_missed = max_missed
        self.missed_count = 0
        self.history = [self.state.copy()]
        self.age = 1

    def predict(self, kf):
        """使用卡尔曼滤波器预测状态"""
        self.state, self.state_cov = kf.predict(self.state, self.state_cov)
        return self.state.copy()

    def update(self, kf, measurement):
        """使用测量更新状态"""
        self.state, self.state_cov = kf.update(self.state, self.state_cov, measurement)
        self.history.append(self.state.copy())
        self.missed_count = 0
        self.age += 1
        return self.state.copy()

    def mark_missed(self):
        """标记为未关联测量，返回是否应该删除该轨迹"""
        self.missed_count += 1
        self.history.append(self.state.copy())
        self.age += 1
        return self.missed_count >= self.max_missed

    def get_history(self, length=None):
        """获取轨迹历史"""
        if length is not None and length < len(self.history):
            return self.history[-length:]
        return self.history.copy()


class KalmanTracker:
    """基于卡尔曼滤波器的多目标跟踪器"""

    def __init__(self, matcher, history_len=4, score_threshold=0.5, max_miss_count=5):
        self.matcher = matcher  # 关联匹配器
        self.kalman_filter = KalmanFilter()
        self.tracks = []  # 活跃轨迹列表
        self.next_track_id = 0
        self.history_len = history_len
        self.score_threshold = score_threshold
        self.max_miss_count = max_miss_count

    def reset(self):
        """重置跟踪器"""
        self.tracks = []
        self.next_track_id = 0

    def initialize_with_tracks(self, initial_tracks):
        """使用初始轨迹初始化跟踪器"""
        self.reset()

        for track_history in initial_tracks:
            # 确保轨迹历史至少有一个点
            if len(track_history) > 0:
                # 使用最新状态初始化跟踪
                latest_state = track_history[-1].astype(np.float32)
                track = Track(latest_state, track_id=self.next_track_id, max_missed=self.max_miss_count)

                # 添加历史状态
                track.history = [state.astype(np.float32) for state in track_history]
                track.age = len(track.history)

                self.tracks.append(track)
                self.next_track_id += 1

    def predict(self):
        """预测所有轨迹的状态"""
        predicted_states = []
        for track in self.tracks:
            state = track.predict(self.kalman_filter)
            predicted_states.append(state)

        return predicted_states

    def update(self, measurements, timestamp=None):
        """
        使用新的测量更新跟踪器

        参数:
        measurements: 当前时刻的测量列表 [num_measurements, state_dim]
        timestamp: 当前时间戳(可选)

        返回:
        predicted_states: 预测的状态
        """
        # 如果没有测量，所有轨迹标记为丢失
        if len(measurements) == 0:
            predicted_states = self.predict()
            self._handle_missing_detections()
            return predicted_states

        # 预测步骤
        predicted_states = self.predict()

        # 如果没有活跃的轨迹，用新测量初始化
        if len(self.tracks) == 0:
            for meas in measurements:
                self._initialize_new_track(meas)
            return []

        # 准备轨迹历史用于关联
        tracks_history, track_ids = self._prepare_tracks_history()

        # 准备测量
        if measurements.shape[1] < 4:  # 如果测量不包含速度信息
            padded_measurements = np.zeros((len(measurements), 4))
            padded_measurements[:, :measurements.shape[1]] = measurements
            measurements_tensor = padded_measurements
        else:
            measurements_tensor = measurements

        # 创建测量掩码 - 所有测量都是有效的
        # 修改为明确的布尔类型
        measurement_mask = np.ones(len(measurements), dtype=bool)

        # 使用匹配器进行数据关联
        association_scores = self.matcher.predict(tracks_history, measurements_tensor, measurement_mask)

        # 使用匈牙利算法进行关联
        assigned_indices = self._assign_measurements(measurements, association_scores)

        # 处理未关联的测量
        self._process_unassigned_measurements(measurements, assigned_indices)

        return predicted_states

    def _prepare_tracks_history(self):
        """准备当前所有轨迹的历史状态"""
        num_tracks = len(self.tracks)

        # 用于存储轨迹历史和ID
        tracks_tensor = np.zeros((num_tracks, self.history_len * 4))
        track_ids = []

        for i, track in enumerate(self.tracks):
            # 获取轨迹历史
            track_id = track.track_id
            track_history = track.get_history(self.history_len)

            # 将轨迹历史展平为一维向量
            flat_history = np.array(track_history).flatten()

            # 确保历史长度正确
            expected_length = self.history_len * 4
            if len(flat_history) > expected_length:
                flat_history = flat_history[-expected_length:]  # 取最新部分
            elif len(flat_history) < expected_length:
                # 如果历史太短，用零填充
                padded_history = np.zeros(expected_length)
                padded_history[-len(flat_history):] = flat_history
                flat_history = padded_history

            tracks_tensor[i, :] = flat_history
            track_ids.append(track_id)

        return tracks_tensor, track_ids

    def _assign_measurements(self, measurements, association_scores):
        """使用多帧关联分配测量"""
        num_tracks = len(self.tracks)
        num_measurements = len(measurements)

        if num_tracks == 0 or num_measurements == 0:
            return []

        # 当前帧关联分数
        current_scores = association_scores.copy()

        # 计算历史一致性分数
        history_scores = np.zeros((num_tracks, num_measurements))

        for i, track in enumerate(self.tracks):
            # 获取轨迹最近的N个历史状态
            history = track.get_history(min(5, track.age))
            if len(history) < 2:
                continue

            # 计算历史速度
            recent_velocity = history[-1][2:4] if len(history[-1]) >= 4 else np.zeros(2)

            for j, meas in enumerate(measurements):
                # 预测位置（基于历史速度）
                pred_pos = history[-1][:2] + recent_velocity

                # 测量位置
                meas_pos = meas[:2]

                # 计算与预测位置的一致性
                dist = np.linalg.norm(pred_pos - meas_pos)
                consistency = np.exp(-0.5 * (dist / 20.0) ** 2)  # 高斯衰减

                # 轨迹方向一致性
                if len(history) >= 3:
                    # 计算历史运动方向
                    hist_dir = history[-1][:2] - history[-3][:2]
                    hist_dir = hist_dir / (np.linalg.norm(hist_dir) + 1e-6)

                    # 计算当前测量与上一状态的方向
                    meas_dir = meas_pos - history[-1][:2]
                    meas_dir = meas_dir / (np.linalg.norm(meas_dir) + 1e-6)

                    # 方向一致性（点积）
                    dir_consistency = np.dot(hist_dir, meas_dir)
                    dir_consistency = max(0, dir_consistency)  # 只考虑正向一致性

                    # 合并一致性分数
                    consistency = consistency * (0.5 + 0.5 * dir_consistency)

                # 历史一致性得分
                history_scores[i, j] = consistency

        # 结合当前分数和历史一致性分数
        combined_scores = current_scores * 0.7 + history_scores * 0.3

        # 使用匈牙利算法找到最优分配
        cost_matrix = -combined_scores  # 转为成本（负分数）
        row_ind, col_ind = linear_assignment_problem(cost_matrix)

        # 收集有效分配
        assigned_tracks = []
        assigned_measurements = []

        for i, j in zip(row_ind, col_ind):
            score = combined_scores[i, j]

            # 只有分数高于阈值的才是有效分配
            if score > self.score_threshold:
                self.tracks[i].update(self.kalman_filter, measurements[j])
                assigned_tracks.append(i)
                assigned_measurements.append(j)

        # 标记未分配的轨迹为丢失
        for i in range(num_tracks):
            if i not in assigned_tracks:
                self.tracks[i].mark_missed()

        # 清理不再活跃的轨迹
        self._handle_missing_detections()

        return assigned_measurements

    def _handle_missing_detections(self):
        """处理丢失的检测，删除长时间未更新的轨迹"""
        active_tracks = []

        for track in self.tracks:
            if track.missed_count < self.max_miss_count:
                active_tracks.append(track)

        self.tracks = active_tracks

    def _process_unassigned_measurements(self, measurements, assigned_indices):
        """
        处理未分配的测量，用于创建新轨迹

        参数:
        measurements: 测量列表
        assigned_indices: 已分配的测量索引列表
        """
        # 创建未分配测量的掩码
        unassigned_mask = np.ones(len(measurements), dtype=bool)
        for idx in assigned_indices:
            unassigned_mask[idx] = False

        # 获取未分配的测量
        unassigned_measurements = measurements[unassigned_mask]

        # 使用未分配的测量创建新轨迹
        for meas in unassigned_measurements:
            self._initialize_new_track(meas)

    def _initialize_new_track(self, measurement):
        """
        使用测量初始化新轨迹

        参数:
        measurement: 测量值
        """
        # 确保测量至少包含位置信息
        if len(measurement) >= 2:
            # 初始化带有零速度的新轨迹（如果测量没有速度信息）
            if len(measurement) < 4:
                initial_state = np.zeros(4, dtype=np.float32)
                initial_state[:len(measurement)] = measurement
            else:
                initial_state = measurement[:4].astype(np.float32)

            # 创建新轨迹
            new_track = Track(
                initial_state,
                track_id=self.next_track_id,
                max_missed=self.max_miss_count
            )
            self.tracks.append(new_track)
            self.next_track_id += 1

    def get_tracks_states(self):
        """
        获取当前所有轨迹的状态

        返回:
        states: 轨迹状态列表 [num_tracks, 4]
        track_ids: 轨迹ID列表 [num_tracks]
        """
        states = []
        track_ids = []

        for track in self.tracks:
            states.append(track.state.copy())
            track_ids.append(track.track_id)

        if not states:  # 如果没有轨迹，返回空数组
            return np.array([]), []

        return np.array(states), track_ids