import math

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2
import os
import pandas as pd
import matplotlib.pyplot as plt
from pylab import mpl
from tqdm import tqdm
import itertools
from scipy.special import gammaln
from scipy.linalg import det, inv

# 设置中文字体
mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei']
mpl.rcParams['axes.unicode_minus'] = False

from TransformerDA import TransformerMatcherWithTraining
from Tracker import KalmanFilter, Track
from ospa_distance import ospa_distance
from utils import track_scenario


class NearestNeighborTracker:
    """最近邻跟踪算法 - 完整实现"""

    def __init__(self, history_len=4, distance_threshold=30.0, max_miss_count=5):
        self.kalman_filter = KalmanFilter()
        self.tracks = []
        self.next_track_id = 0
        self.history_len = history_len
        self.distance_threshold = distance_threshold
        self.max_miss_count = max_miss_count

        # 轨迹管理参数
        self.min_track_length = 3  # 最小轨迹长度才认为是稳定轨迹
        self.track_confirmation_threshold = 2  # 连续关联次数确认轨迹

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
                track.confirmed = True  # 初始轨迹认为已确认
                track.hit_streak = len(track.history)
                self.tracks.append(track)
                self.next_track_id += 1

    def update(self, measurements, timestamp=None):
        if len(measurements) == 0:
            predicted_states = self.predict()
            self._handle_missing_detections()
            return predicted_states

        predicted_states = self.predict()

        if len(self.tracks) == 0:
            for meas in measurements:
                self._initialize_new_track(meas)
            return []

        # 计算所有轨迹与测量之间的代价矩阵
        num_tracks = len(self.tracks)
        num_measurements = len(measurements)

        # 使用马氏距离而不是欧几里得距离
        cost_matrix = np.full((num_tracks, num_measurements), self.distance_threshold * 2)

        for i, track in enumerate(self.tracks):
            for j, meas in enumerate(measurements):
                # 计算马氏距离
                innovation = meas[:2] - self.kalman_filter.H @ track.state
                S = self.kalman_filter.H @ track.state_cov @ self.kalman_filter.H.T + self.kalman_filter.R

                try:
                    mahalanobis_dist = np.sqrt(innovation.T @ inv(S) @ innovation)
                    cost_matrix[i, j] = mahalanobis_dist
                except np.linalg.LinAlgError:
                    # 如果协方差矩阵奇异，退回到欧几里得距离
                    euclidean_dist = np.sqrt(np.sum((track.state[:2] - meas[:2]) ** 2))
                    cost_matrix[i, j] = euclidean_dist

        # 使用匈牙利算法进行最优分配
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        # 处理分配结果，应用距离门限
        assigned_tracks = set()
        assigned_measurements = set()

        for i, j in zip(row_ind, col_ind):
            if cost_matrix[i, j] <= self.distance_threshold:
                # 有效关联
                self.tracks[i].update(self.kalman_filter, measurements[j])
                self._update_track_status(self.tracks[i], True)
                assigned_tracks.add(i)
                assigned_measurements.add(j)

        # 处理未分配的轨迹
        for i in range(num_tracks):
            if i not in assigned_tracks:
                should_delete = self.tracks[i].mark_missed()
                self._update_track_status(self.tracks[i], False)

        # 处理未分配的测量，创建新轨迹
        for j in range(num_measurements):
            if j not in assigned_measurements:
                self._initialize_new_track(measurements[j])

        # 清理无效轨迹
        self._handle_missing_detections()
        return predicted_states

    def _update_track_status(self, track, is_associated):
        """更新轨迹状态"""
        if not hasattr(track, 'confirmed'):
            track.confirmed = False
        if not hasattr(track, 'hit_streak'):
            track.hit_streak = 0

        if is_associated:
            track.hit_streak += 1
            if track.hit_streak >= self.track_confirmation_threshold:
                track.confirmed = True
        else:
            track.hit_streak = 0

    def predict(self):
        predicted_states = []
        for track in self.tracks:
            state = track.predict(self.kalman_filter)
            predicted_states.append(state)
        return predicted_states

    def _handle_missing_detections(self):
        active_tracks = []
        for track in self.tracks:
            # 只保留确认的轨迹或者刚初始化的轨迹
            if track.missed_count < self.max_miss_count:
                if hasattr(track, 'confirmed') and track.confirmed:
                    active_tracks.append(track)
                elif track.age <= self.track_confirmation_threshold:
                    active_tracks.append(track)
        self.tracks = active_tracks

    def _initialize_new_track(self, measurement):
        if len(measurement) >= 2:
            if len(measurement) < 4:
                initial_state = np.zeros(4, dtype=np.float32)
                initial_state[:len(measurement)] = measurement
            else:
                initial_state = measurement[:4].astype(np.float32)

            new_track = Track(initial_state, track_id=self.next_track_id, max_missed=self.max_miss_count)
            new_track.confirmed = False
            new_track.hit_streak = 1
            self.tracks.append(new_track)
            self.next_track_id += 1

    def get_tracks_states(self):
        states = []
        track_ids = []
        for track in self.tracks:
            # 只返回确认的轨迹
            if hasattr(track, 'confirmed') and track.confirmed:
                states.append(track.state.copy())
                track_ids.append(track.track_id)

        if not states:
            return np.array([]), []
        return np.array(states), track_ids


class PDATracker:
    """概率数据关联跟踪算法 - 完整实现"""

    def __init__(self, history_len=4, detection_prob=0.95, false_alarm_rate=0.1,
                 gate_threshold=9.21, max_miss_count=5, surveillance_volume=1000000):
        self.kalman_filter = KalmanFilter()
        self.tracks = []
        self.next_track_id = 0
        self.history_len = history_len
        self.detection_prob = detection_prob
        self.false_alarm_rate = false_alarm_rate
        self.gate_threshold = gate_threshold  # χ² 分布的门限值
        self.max_miss_count = max_miss_count
        self.surveillance_volume = surveillance_volume  # 监视区域体积

        # PDA特定参数
        self.spatial_density = self.false_alarm_rate / self.surveillance_volume
        self.min_association_prob = 0.01  # 最小关联概率阈值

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
                track.detection_history = [True] * len(track.history)
                self.tracks.append(track)
                self.next_track_id += 1

    def update(self, measurements, timestamp=None):
        if len(measurements) == 0:
            predicted_states = self.predict()
            self._handle_missing_detections()
            return predicted_states

        predicted_states = self.predict()

        if len(self.tracks) == 0:
            for meas in measurements:
                self._initialize_new_track(meas)
            return []

        # 对每个轨迹独立进行PDA更新
        for track in self.tracks:
            self._pda_update_track(track, measurements)

        # 处理未关联的测量，可能创建新轨迹
        self._handle_unassociated_measurements(measurements)

        self._handle_missing_detections()
        return predicted_states

    def _pda_update_track(self, track, measurements):
        """对单个轨迹进行完整的PDA更新"""
        # 预测步骤
        x_pred, P_pred = self.kalman_filter.predict(track.state, track.state_cov)

        # 门限测试 - 找到所有在门限内的测量
        gated_measurements = []
        gated_indices = []
        likelihoods = []

        for i, meas in enumerate(measurements):
            z = meas[:2]  # 位置测量

            # 计算新息和新息协方差
            innovation = z - self.kalman_filter.H @ x_pred
            S = self.kalman_filter.H @ P_pred @ self.kalman_filter.H.T + self.kalman_filter.R

            try:
                # 马氏距离的平方
                mahalanobis_dist_sq = innovation.T @ inv(S) @ innovation

                # 门限测试
                if mahalanobis_dist_sq <= self.gate_threshold:
                    gated_measurements.append(meas)
                    gated_indices.append(i)

                    # 计算似然函数
                    det_S = det(S)
                    if det_S > 1e-10:  # 避免数值问题
                        likelihood = np.exp(-0.5 * mahalanobis_dist_sq) / np.sqrt((2 * np.pi) ** 2 * det_S)
                        likelihoods.append(likelihood)
                    else:
                        likelihoods.append(1e-10)

            except (np.linalg.LinAlgError, ValueError):
                # 处理数值不稳定情况
                continue

        # 如果没有门限内的测量
        if not gated_measurements:
            track.state = x_pred
            track.state_cov = P_pred
            track.mark_missed()
            if hasattr(track, 'detection_history'):
                track.detection_history.append(False)
            return

        # 计算关联概率
        num_gated = len(gated_measurements)
        association_probs = self._calculate_association_probabilities(likelihoods, S)

        # PDA状态更新
        self._pda_state_update(track, x_pred, P_pred, gated_measurements,
                               association_probs, likelihoods, S)

        if hasattr(track, 'detection_history'):
            track.detection_history.append(True)

    def _calculate_association_probabilities(self, likelihoods, S):
        """计算关联概率"""
        num_measurements = len(likelihoods)

        # 计算门限区域体积
        gate_volume = np.pi * np.sqrt(det(self.gate_threshold * S))

        # 虚警密度
        lambda_fa = self.spatial_density * gate_volume

        # 计算未归一化的关联概率
        # β₀: 无关联概率
        beta_0 = (1 - self.detection_prob) + self.detection_prob * lambda_fa

        # βᵢ: 与第i个测量关联的概率
        beta_i = []
        for likelihood in likelihoods:
            beta_i.append(self.detection_prob * likelihood)

        # 归一化
        total_prob = beta_0 + sum(beta_i)

        if total_prob > 1e-10:
            beta_0 /= total_prob
            beta_i = [b / total_prob for b in beta_i]
        else:
            # 数值问题处理
            beta_0 = 1.0
            beta_i = [0.0] * len(beta_i)

        return beta_0, beta_i

    def _pda_state_update(self, track, x_pred, P_pred, gated_measurements,
                          association_probs, likelihoods, S):
        """PDA状态和协方差更新"""
        beta_0, beta_i = association_probs

        # 计算混合新息
        mixed_innovation = np.zeros(2)
        for i, meas in enumerate(gated_measurements):
            z = meas[:2]
            innovation = z - self.kalman_filter.H @ x_pred
            mixed_innovation += beta_i[i] * innovation

        # 卡尔曼增益
        try:
            K = P_pred @ self.kalman_filter.H.T @ inv(S)
        except np.linalg.LinAlgError:
            K = np.zeros((4, 2))

        # 状态更新
        x_updated = x_pred + K @ mixed_innovation

        # 协方差更新 - 包含关联不确定性
        # P^k|k = β₀P^k|k-1 + Σᵢβᵢ[I - KH]P^k|k-1 + K[Σᵢβᵢ(νᵢ - ν̄)(νᵢ - ν̄)ᵀ]Kᵀ

        # 第一项：无关联情况
        P_updated = beta_0 * P_pred

        # 第二项：关联情况的平均协方差
        P_update_matrix = (np.eye(4) - K @ self.kalman_filter.H) @ P_pred
        for i in range(len(gated_measurements)):
            P_updated += beta_i[i] * P_update_matrix

        # 第三项：新息不确定性
        spread_of_innovations = np.zeros((2, 2))
        for i, meas in enumerate(gated_measurements):
            z = meas[:2]
            innovation = z - self.kalman_filter.H @ x_pred
            diff = innovation - mixed_innovation
            spread_of_innovations += beta_i[i] * np.outer(diff, diff)

        P_updated += K @ spread_of_innovations @ K.T

        # 更新轨迹
        track.state = x_updated
        track.state_cov = P_updated
        track.history.append(track.state.copy())
        track.missed_count = 0
        track.age += 1

    def _handle_unassociated_measurements(self, measurements):
        """处理可能未被关联的测量，创建新轨迹"""
        # 简化版本：假设所有测量都可能创建新轨迹
        # 实际应用中需要更复杂的新轨迹初始化策略

        # 计算每个测量被现有轨迹关联的概率
        measurement_association_probs = np.zeros(len(measurements))

        for i, meas in enumerate(measurements):
            max_prob = 0.0
            for track in self.tracks:
                # 快速计算关联概率
                z = meas[:2]
                innovation = z - self.kalman_filter.H @ track.state
                S = self.kalman_filter.H @ track.state_cov @ self.kalman_filter.H.T + self.kalman_filter.R

                try:
                    mahalanobis_dist_sq = innovation.T @ inv(S) @ innovation
                    if mahalanobis_dist_sq <= self.gate_threshold:
                        prob = np.exp(-0.5 * mahalanobis_dist_sq)
                        max_prob = max(max_prob, prob)
                except:
                    continue

            measurement_association_probs[i] = max_prob

        # 对于关联概率低的测量，考虑创建新轨迹
        new_track_threshold = 0.1
        for i, prob in enumerate(measurement_association_probs):
            if prob < new_track_threshold:
                self._initialize_new_track(measurements[i])

    def predict(self):
        predicted_states = []
        for track in self.tracks:
            state = track.predict(self.kalman_filter)
            predicted_states.append(state)
        return predicted_states

    def _handle_missing_detections(self):
        active_tracks = []
        for track in self.tracks:
            if track.missed_count < self.max_miss_count:
                active_tracks.append(track)
        self.tracks = active_tracks

    def _initialize_new_track(self, measurement):
        if len(measurement) >= 2:
            if len(measurement) < 4:
                initial_state = np.zeros(4, dtype=np.float32)
                initial_state[:len(measurement)] = measurement
            else:
                initial_state = measurement[:4].astype(np.float32)

            new_track = Track(initial_state, track_id=self.next_track_id, max_missed=self.max_miss_count)
            new_track.detection_history = [True]
            self.tracks.append(new_track)
            self.next_track_id += 1

    def get_tracks_states(self):
        states = []
        track_ids = []
        for track in self.tracks:
            states.append(track.state.copy())
            track_ids.append(track.track_id)

        if not states:
            return np.array([]), []
        return np.array(states), track_ids


class JPDATracker:
    """联合概率数据关联跟踪算法 - 完整实现"""

    def __init__(self, history_len=4, detection_prob=0.95, false_alarm_rate=0.1,
                 gate_threshold=9.21, max_miss_count=5, surveillance_volume=1000000,
                 max_hypotheses=1000):
        self.kalman_filter = KalmanFilter()
        self.tracks = []
        self.next_track_id = 0
        self.history_len = history_len
        self.detection_prob = detection_prob
        self.false_alarm_rate = false_alarm_rate
        self.gate_threshold = gate_threshold
        self.max_miss_count = max_miss_count
        self.surveillance_volume = surveillance_volume
        self.max_hypotheses = max_hypotheses  # 限制假设数量避免组合爆炸

        # JPDA特定参数
        self.spatial_density = self.false_alarm_rate / self.surveillance_volume
        self.min_hypothesis_prob = 1e-6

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
                self.tracks.append(track)
                self.next_track_id += 1

    def update(self, measurements, timestamp=None):
        if len(measurements) == 0:
            predicted_states = self.predict()
            self._handle_missing_detections()
            return predicted_states

        predicted_states = self.predict()

        if len(self.tracks) == 0:
            for meas in measurements:
                self._initialize_new_track(meas)
            return []

        # JPDA核心算法
        self._jpda_update(measurements)
        self._handle_missing_detections()
        return predicted_states

    def _jpda_update(self, measurements):
        """JPDA联合更新算法"""
        num_tracks = len(self.tracks)
        num_measurements = len(measurements)

        if num_tracks == 0 or num_measurements == 0:
            return

        # 第一步：预测所有轨迹
        predicted_states = []
        predicted_covs = []
        innovations_all = []
        innovation_covs_all = []
        kalman_gains_all = []

        for track in self.tracks:
            x_pred, P_pred = self.kalman_filter.predict(track.state, track.state_cov)
            predicted_states.append(x_pred)
            predicted_covs.append(P_pred)

            # 为每个测量计算新息和相关矩阵
            innovations = []
            innovation_covs = []
            kalman_gains = []

            for meas in measurements:
                z = meas[:2]
                innovation = z - self.kalman_filter.H @ x_pred
                S = self.kalman_filter.H @ P_pred @ self.kalman_filter.H.T + self.kalman_filter.R

                try:
                    K = P_pred @ self.kalman_filter.H.T @ inv(S)
                except np.linalg.LinAlgError:
                    K = np.zeros((4, 2))

                innovations.append(innovation)
                innovation_covs.append(S)
                kalman_gains.append(K)

            innovations_all.append(innovations)
            innovation_covs_all.append(innovation_covs)
            kalman_gains_all.append(kalman_gains)

        # 第二步：门限测试和似然计算
        gate_matrix, likelihood_matrix = self._compute_gating_and_likelihoods(
            predicted_states, predicted_covs, measurements, innovations_all, innovation_covs_all
        )

        # 第三步：生成所有可行的关联假设
        feasible_hypotheses = self._generate_all_feasible_hypotheses(gate_matrix)

        # 第四步：计算每个假设的概率
        hypothesis_probabilities = self._calculate_hypothesis_probabilities(
            feasible_hypotheses, likelihood_matrix, num_tracks, num_measurements
        )

        # 第五步：计算边际关联概率
        marginal_probabilities = self._calculate_marginal_association_probabilities(
            feasible_hypotheses, hypothesis_probabilities, num_tracks, num_measurements
        )

        # 第六步：使用边际概率更新所有轨迹
        self._update_tracks_with_marginal_probabilities(
            marginal_probabilities, predicted_states, predicted_covs,
            measurements, innovations_all, innovation_covs_all, kalman_gains_all
        )

        # 第七步：处理新轨迹初始化
        self._handle_track_initialization(measurements, marginal_probabilities)

    def _compute_gating_and_likelihoods(self, predicted_states, predicted_covs,
                                        measurements, innovations_all, innovation_covs_all):
        """计算门限矩阵和似然矩阵"""
        num_tracks = len(predicted_states)
        num_measurements = len(measurements)

        gate_matrix = np.zeros((num_tracks, num_measurements), dtype=bool)
        likelihood_matrix = np.zeros((num_tracks, num_measurements))

        for i in range(num_tracks):
            for j in range(num_measurements):
                innovation = innovations_all[i][j]
                S = innovation_covs_all[i][j]

                try:
                    # 马氏距离平方
                    mahalanobis_dist_sq = innovation.T @ inv(S) @ innovation

                    # 门限测试
                    gate_matrix[i, j] = mahalanobis_dist_sq <= self.gate_threshold

                    if gate_matrix[i, j]:
                        # 计算似然
                        det_S = det(S)
                        if det_S > 1e-12:
                            likelihood = np.exp(-0.5 * mahalanobis_dist_sq) / np.sqrt((2 * np.pi) ** 2 * det_S)
                            likelihood_matrix[i, j] = likelihood
                        else:
                            likelihood_matrix[i, j] = 1e-12

                except (np.linalg.LinAlgError, ValueError):
                    gate_matrix[i, j] = False
                    likelihood_matrix[i, j] = 0.0

        return gate_matrix, likelihood_matrix

    def _generate_all_feasible_hypotheses(self, gate_matrix):
        """生成所有可行的关联假设"""
        num_tracks, num_measurements = gate_matrix.shape

        # 每个轨迹可以关联到的测量列表
        possible_associations = []
        for i in range(num_tracks):
            possible_meas = [-1]  # -1表示无关联
            for j in range(num_measurements):
                if gate_matrix[i, j]:
                    possible_meas.append(j)
            possible_associations.append(possible_meas)

        # 生成所有可能的关联组合
        all_combinations = list(itertools.product(*possible_associations))

        # 过滤掉不可行的假设（同一测量被多个轨迹关联）
        feasible_hypotheses = []
        for combination in all_combinations:
            # 检查是否有重复的非负关联
            associations = [assoc for assoc in combination if assoc >= 0]
            if len(associations) == len(set(associations)):  # 无重复
                feasible_hypotheses.append(combination)

        # 如果假设数量过多，进行剪枝
        if len(feasible_hypotheses) > self.max_hypotheses:
            # 简单剪枝：保留包含更多关联的假设
            hypothesis_scores = []
            for hypothesis in feasible_hypotheses:
                score = sum(1 for assoc in hypothesis if assoc >= 0)
                hypothesis_scores.append(score)

            # 按分数降序排序，保留前max_hypotheses个
            sorted_indices = np.argsort(hypothesis_scores)[::-1]
            feasible_hypotheses = [feasible_hypotheses[i] for i in sorted_indices[:self.max_hypotheses]]

        return feasible_hypotheses

    def _calculate_hypothesis_probabilities(self, hypotheses, likelihood_matrix,
                                            num_tracks, num_measurements):
        """计算每个假设的概率"""
        hypothesis_probs = []

        for hypothesis in hypotheses:
            prob = 1.0
            associated_measurements = set()

            # 计算轨迹关联部分的概率
            for track_idx, meas_idx in enumerate(hypothesis):
                if meas_idx >= 0:  # 有关联
                    associated_measurements.add(meas_idx)
                    # P(检测到) × P(测量|轨迹)
                    prob *= self.detection_prob * likelihood_matrix[track_idx, meas_idx]
                else:  # 无关联
                    # P(未检测到)
                    prob *= (1 - self.detection_prob)

            # 计算虚警部分的概率
            num_false_alarms = num_measurements - len(associated_measurements)
            if num_false_alarms > 0:
                # 泊松分布的虚警概率
                expected_false_alarms = self.false_alarm_rate * self.surveillance_volume
                prob *= (expected_false_alarms ** num_false_alarms) * np.exp(-expected_false_alarms) / math.factorial(num_false_alarms)

            hypothesis_probs.append(prob)

        # 归一化概率
        total_prob = sum(hypothesis_probs)
        if total_prob > 1e-15:
            hypothesis_probs = [p / total_prob for p in hypothesis_probs]
        else:
            # 均匀分布作为备选
            hypothesis_probs = [1.0 / len(hypotheses)] * len(hypotheses)

        return hypothesis_probs

    def _calculate_marginal_association_probabilities(self, hypotheses, hypothesis_probs,
                                                      num_tracks, num_measurements):
        """计算边际关联概率"""
        # marginal_probs[i][j] = 轨迹i与测量j关联的概率
        # marginal_probs[i][-1] = 轨迹i无关联的概率
        marginal_probs = np.zeros((num_tracks, num_measurements + 1))

        for hyp_idx, (hypothesis, prob) in enumerate(zip(hypotheses, hypothesis_probs)):
            for track_idx, meas_idx in enumerate(hypothesis):
                if meas_idx >= 0:
                    marginal_probs[track_idx, meas_idx] += prob
                else:
                    marginal_probs[track_idx, -1] += prob  # 无关联

        return marginal_probs

    def _update_tracks_with_marginal_probabilities(self, marginal_probs, predicted_states,
                                                   predicted_covs, measurements,
                                                   innovations_all, innovation_covs_all,
                                                   kalman_gains_all):
        """使用边际概率更新所有轨迹"""
        num_tracks = len(self.tracks)
        num_measurements = len(measurements)

        for i in range(num_tracks):
            track = self.tracks[i]
            x_pred = predicted_states[i]
            P_pred = predicted_covs[i]

            # 计算混合新息
            mixed_innovation = np.zeros(2)
            for j in range(num_measurements):
                if marginal_probs[i, j] > 1e-6:  # 忽略极小概率
                    innovation = innovations_all[i][j]
                    mixed_innovation += marginal_probs[i, j] * innovation

            # 状态更新
            if len(kalman_gains_all[i]) > 0:
                K = kalman_gains_all[i][0]  # 假设所有测量的K矩阵相同（简化）
                x_updated = x_pred + K @ mixed_innovation
            else:
                x_updated = x_pred

            # 协方差更新 - 完整的JPDA协方差更新
            P_updated = marginal_probs[i, -1] * P_pred  # 无关联部分

            # 关联部分的协方差
            for j in range(num_measurements):
                if marginal_probs[i, j] > 1e-6:
                    K = kalman_gains_all[i][j]
                    P_j = (np.eye(4) - K @ self.kalman_filter.H) @ P_pred
                    P_updated += marginal_probs[i, j] * P_j

            # 关联不确定性项
            innovation_spread = np.zeros((2, 2))
            for j in range(num_measurements):
                if marginal_probs[i, j] > 1e-6:
                    innovation = innovations_all[i][j]
                    diff = innovation - mixed_innovation
                    innovation_spread += marginal_probs[i, j] * np.outer(diff, diff)

            if len(kalman_gains_all[i]) > 0:
                K = kalman_gains_all[i][0]
                P_updated += K @ innovation_spread @ K.T

            # 更新轨迹状态
            track.state = x_updated
            track.state_cov = P_updated
            track.history.append(track.state.copy())

            # 更新丢失计数
            association_prob = np.sum(marginal_probs[i, :-1])  # 总关联概率
            if association_prob > 0.5:
                track.missed_count = 0
            else:
                track.mark_missed()

            track.age += 1

    def _handle_track_initialization(self, measurements, marginal_probs):
        """处理新轨迹初始化"""
        num_measurements = len(measurements)

        # 计算每个测量的总关联概率
        measurement_association_probs = np.sum(marginal_probs[:, :-1], axis=0)

        # 对于关联概率低的测量，考虑初始化新轨迹
        new_track_threshold = 0.3  # 如果测量的总关联概率低于此值，考虑新轨迹

        for j in range(num_measurements):
            if j < len(measurement_association_probs):
                if measurement_association_probs[j] < new_track_threshold:
                    # 使用更严格的条件来避免过多的虚假轨迹
                    if np.random.random() < (1 - measurement_association_probs[j]):
                        self._initialize_new_track(measurements[j])

    def predict(self):
        predicted_states = []
        for track in self.tracks:
            state = track.predict(self.kalman_filter)
            predicted_states.append(state)
        return predicted_states

    def _handle_missing_detections(self):
        active_tracks = []
        for track in self.tracks:
            if track.missed_count < self.max_miss_count:
                active_tracks.append(track)
        self.tracks = active_tracks

    def _initialize_new_track(self, measurement):
        if len(measurement) >= 2:
            if len(measurement) < 4:
                initial_state = np.zeros(4, dtype=np.float32)
                initial_state[:len(measurement)] = measurement
            else:
                initial_state = measurement[:4].astype(np.float32)

            new_track = Track(initial_state, track_id=self.next_track_id, max_missed=self.max_miss_count)
            self.tracks.append(new_track)
            self.next_track_id += 1

    def get_tracks_states(self):
        states = []
        track_ids = []
        for track in self.tracks:
            states.append(track.state.copy())
            track_ids.append(track.track_id)

        if not states:
            return np.array([]), []
        return np.array(states), track_ids


def track_scenario_with_algorithm(tracker, true_trajectories, measurements, history_len):
    """使用指定算法跟踪场景"""
    # 使用初始轨迹初始化跟踪器
    initial_tracks = [track[:history_len] for track in true_trajectories]
    tracker.initialize_with_tracks(initial_tracks)

    # 跟踪结果
    tracking_results = []

    # 对每个时间步进行跟踪
    for t in range(history_len, len(measurements)):
        current_meas = measurements[t]

        if len(current_meas) == 0:
            current_meas = np.zeros((0, true_trajectories[0].shape[1]))

        # 更新跟踪器
        predicted_states = tracker.update(current_meas, timestamp=t)

        # 获取跟踪状态
        track_states, track_ids = tracker.get_tracks_states()

        # 保存跟踪结果
        tracking_results.append({
            'timestamp': t,
            'states': track_states.copy() if len(track_states) > 0 else np.array([]),
            'ids': track_ids.copy(),
            'measurements': current_meas.copy()
        })

    return tracking_results


def calculate_ospa_for_scenario(tracking_results, true_trajectories, history_len, c=100.0, p=1):
    """计算单个场景的OSPA距离"""
    ospa_values = []

    for t, result in enumerate(tracking_results):
        timestamp = result['timestamp']
        actual_t = timestamp - history_len

        # 收集真实状态
        X = []
        for traj in true_trajectories:
            if actual_t < len(traj):
                X.append(traj[actual_t])

        # 获取估计状态
        Y = result['states']

        # 计算OSPA距离
        ospa, _, _ = ospa_distance(np.array(X), Y, c, p)
        ospa_values.append(ospa)

    return ospa_values


def compare_tracking_algorithms(test_data_path, model_path, output_dir, num_scenarios=40):
    """比较四种跟踪算法的性能"""

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 配置参数
    config = {
        'history_len': 4,
        'state_dim': 4,
        'max_measurements': 20,
        'max_tracks': 5,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }

    # 加载测试数据
    print("加载测试数据...")
    data = np.load(test_data_path, allow_pickle=True)
    true_trajectories = data['true_trajectories']
    measurements = data['measurements']

    # 限制场景数量
    num_scenarios = min(num_scenarios, len(true_trajectories))
    print(f"将评估 {num_scenarios} 个场景")

    # 初始化结果存储
    results = {
        'Transformer': {'ospa_per_scenario': [], 'avg_ospa': []},
        'NN': {'ospa_per_scenario': [], 'avg_ospa': []},
        'PDA': {'ospa_per_scenario': [], 'avg_ospa': []},
        'JPDA': {'ospa_per_scenario': [], 'avg_ospa': []}
    }

    # 初始化跟踪器
    print("初始化跟踪器...")

    # 1. Transformer跟踪器
    from Tracker import KalmanTracker
    transformer_matcher = TransformerMatcherWithTraining(
        state_dim=config['state_dim'],
        history_len=config['history_len'],
        d_model=64,
        nhead=4,
        num_layers=2,
        dropout=0.1,
        max_measurements=config['max_measurements'],
        max_tracks=config['max_tracks'],
        device=config['device']
    )
    transformer_matcher.load_model(model_path)

    transformer_tracker = KalmanTracker(
        matcher=transformer_matcher,
        history_len=config['history_len'],
        score_threshold=0.2,
        max_miss_count=10
    )

    # 2. 最近邻跟踪器
    nn_tracker = NearestNeighborTracker(
        history_len=config['history_len'],
        distance_threshold=30.0,
        max_miss_count=10
    )

    # 3. PDA跟踪器
    pda_tracker = PDATracker(
        history_len=config['history_len'],
        detection_prob=0.95,
        false_alarm_rate=0.1,
        gate_threshold=9.21,
        max_miss_count=10,
        surveillance_volume=1000000
    )

    # 4. JPDA跟踪器
    jpda_tracker = JPDATracker(
        history_len=config['history_len'],
        detection_prob=0.95,
        false_alarm_rate=0.1,
        gate_threshold=9.21,
        max_miss_count=10,
        surveillance_volume=1000000,
        max_hypotheses=500  # 限制假设数量
    )

    # 跟踪算法列表
    trackers = {
        'Transformer': transformer_tracker,
        'NN': nn_tracker,
        'PDA': pda_tracker,
        'JPDA': jpda_tracker
    }

    # 评估每个场景
    print("开始评估...")
    for scenario_idx in tqdm(range(num_scenarios), desc="评估场景"):
        scenario_tracks = true_trajectories[scenario_idx]
        scenario_measurements = measurements[scenario_idx]

        # 对每种算法进行跟踪
        for algo_name, tracker in trackers.items():
            try:
                # 跟踪场景
                if algo_name == 'Transformer':
                    tracking_results = track_scenario(tracker, scenario_tracks, scenario_measurements,
                                                      config['history_len'])
                else:
                    tracking_results = track_scenario_with_algorithm(tracker, scenario_tracks, scenario_measurements,
                                                                     config['history_len'])

                # 计算OSPA距离
                ospa_values = calculate_ospa_for_scenario(tracking_results, scenario_tracks, config['history_len'])

                # 存储结果
                avg_ospa = np.mean(ospa_values) if ospa_values else float('inf')
                results[algo_name]['ospa_per_scenario'].append(ospa_values)
                results[algo_name]['avg_ospa'].append(avg_ospa)

            except Exception as e:
                print(f"场景 {scenario_idx}, 算法 {algo_name} 出错: {e}")
                results[algo_name]['ospa_per_scenario'].append([])
                results[algo_name]['avg_ospa'].append(float('inf'))

    # 计算统计结果
    print("\n计算统计结果...")
    statistics = {}
    for algo_name in trackers.keys():
        valid_ospa = [x for x in results[algo_name]['avg_ospa'] if not np.isinf(x)]
        if valid_ospa:
            statistics[algo_name] = {
                'mean': np.mean(valid_ospa),
                'std': np.std(valid_ospa),
                'median': np.median(valid_ospa),
                'min': np.min(valid_ospa),
                'max': np.max(valid_ospa),
                'valid_scenarios': len(valid_ospa)
            }
        else:
            statistics[algo_name] = {
                'mean': float('inf'),
                'std': 0,
                'median': float('inf'),
                'min': float('inf'),
                'max': float('inf'),
                'valid_scenarios': 0
            }

    # 打印结果
    print("\n=== 跟踪算法性能比较结果 ===")
    print(f"评估场景数: {num_scenarios}")
    print("-" * 80)
    print(f"{'算法':<12} {'平均OSPA':<12} {'标准差':<12} {'中位数':<12} {'最小值':<12} {'最大值':<12}")
    print("-" * 80)

    for algo_name, stats in statistics.items():
        print(
            f"{algo_name:<12} {stats['mean']:<12.4f} {stats['std']:<12.4f} {stats['median']:<12.4f} {stats['min']:<12.4f} {stats['max']:<12.4f}")

    # 保存详细结果
    save_comparison_results(results, statistics, output_dir, num_scenarios)

    # 生成图表
    plot_comparison_results(results, statistics, output_dir)

    return results, statistics


def save_comparison_results(results, statistics, output_dir, num_scenarios):
    """保存比较结果"""

    # 保存统计结果到CSV
    stats_df = pd.DataFrame(statistics).T
    stats_df.to_csv(os.path.join(output_dir, 'algorithm_comparison_statistics.csv'))

    # 保存每个场景的平均OSPA
    scenario_results = {}
    for algo_name in results.keys():
        scenario_results[f'{algo_name}_avg_ospa'] = results[algo_name]['avg_ospa']

    scenario_df = pd.DataFrame(scenario_results)
    scenario_df.index.name = 'scenario_id'
    scenario_df.to_csv(os.path.join(output_dir, 'scenario_ospa_results.csv'))

    # 保存原始数据
    np.savez_compressed(
        os.path.join(output_dir, 'detailed_results.npz'),
        **results
    )

    print(f"结果已保存到 {output_dir}")


def plot_comparison_results(results, statistics, output_dir):
    """绘制场景平均OSPA趋势图"""

    plt.figure(figsize=(12, 8))

    # 获取算法列表
    algorithms = list(statistics.keys())

    # 场景平均OSPA趋势图
    for algo in algorithms:
        valid_indices = []
        valid_values = []
        for i, ospa in enumerate(results[algo]['avg_ospa']):
            if not np.isinf(ospa):
                valid_indices.append(i)
                valid_values.append(ospa)

        if valid_values:
            plt.plot(valid_indices, valid_values, marker='o', label=algo, alpha=0.7, linewidth=2)

    plt.title('各场景OSPA距离', fontsize=16)
    plt.xlabel('场景ID', fontsize=14)
    plt.ylabel('平均OSPA距离', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'scenario_ospa_trend.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"场景OSPA趋势图已保存到 {output_dir}")

def main():
    """主函数"""

    # 设置路径
    test_data_path = 'dense_crossing_datasets/dense_crossing_test.npz'
    model_path = 'models/final_model.pt'
    output_dir = 'results/algorithm_comparison'

    # 检查文件是否存在
    if not os.path.exists(test_data_path):
        print(f"错误: 测试数据文件未找到: {test_data_path}")
        return

    if not os.path.exists(model_path):
        print(f"错误: 模型文件未找到: {model_path}")
        return

    print("=== 多目标跟踪算法性能比较 ===")
    print(f"测试数据: {test_data_path}")
    print(f"Transformer模型: {model_path}")
    print(f"输出目录: {output_dir}")

    # 运行比较
    try:
        results, statistics = compare_tracking_algorithms(
            test_data_path=test_data_path,
            model_path=model_path,
            output_dir=output_dir,
            num_scenarios=40
        )

        print("\n=== 比较完成 ===")
        print("最佳算法排序（按平均OSPA）:")

        # 排序算法
        sorted_algos = sorted(statistics.items(), key=lambda x: x[1]['mean'])
        for i, (algo, stats) in enumerate(sorted_algos, 1):
            print(f"{i}. {algo}: {stats['mean']:.4f}")

    except Exception as e:
        print(f"比较过程中出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()