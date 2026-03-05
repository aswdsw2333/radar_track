import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import time
from datetime import datetime
from sklearn.metrics import precision_recall_curve, average_precision_score

from TransformerDA import TransformerMatcherWithTraining, TransformerMatcher
from Tracker import KalmanTracker, KalmanFilter
import matplotlib.pyplot as plt
from pylab import mpl
from utils import linear_assignment_problem, calculate_tracking_metrics, track_scenario

mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 指定默认字体：解决plot不能显示中文问题
mpl.rcParams['axes.unicode_minus'] = False  # 解决保存图像是负号'-'显示为方块的问题


# 数据集处理
class MultiTargetTrackingDataset(Dataset):
    """多目标跟踪数据集"""

    def __init__(self, data_path, history_len=4, state_dim=4, max_measurements=20, max_tracks=5):
        """
        初始化数据集

        参数:
        data_path -- 数据文件路径(.npz)
        history_len -- 历史轨迹长度
        state_dim -- 状态向量维度
        max_measurements -- 每个时间步的最大量测数量
        max_tracks -- 最大轨迹数量
        """
        print(f"初始化数据集: {data_path}")
        self.data = np.load(data_path, allow_pickle=True)

        self.history_len = history_len
        self.state_dim = state_dim
        self.max_measurements = max_measurements
        self.max_tracks = max_tracks

        # 加载数据
        true_trajectories = self.data['true_trajectories']
        measurements = self.data['measurements']

        # 处理关联矩阵
        association_matrices = None
        if 'association_matrices' in self.data:
            association_matrices = self.data['association_matrices']

        # 创建场景列表
        self.scenarios = []
        for i in range(len(true_trajectories)):
            scenario_data = {
                'true_trajectories': true_trajectories[i],
                'measurements': measurements[i]
            }

            # 添加关联矩阵（如果存在）
            if association_matrices is not None:
                scenario_data['association_matrices'] = association_matrices[i]

            self.scenarios.append(scenario_data)

    def __len__(self):
        """返回样本总数"""
        total_samples = 0
        for scenario in self.scenarios:
            time_steps = len(scenario['measurements'])
            if time_steps > self.history_len:
                total_samples += (time_steps - self.history_len)
        return total_samples

    def _safe_array_conversion(self, data, target_shape=None, dtype=np.float32):
        """安全地转换数组，处理object类型"""
        if isinstance(data, np.ndarray):
            if data.dtype == np.object_:
                # 如果是object数组，尝试提取数值数据
                try:
                    if hasattr(data, 'item'):
                        # 如果是单个对象
                        data = data.item()

                    # 转换为数值数组
                    if isinstance(data, (list, tuple)):
                        data = np.array(data, dtype=dtype)
                    elif isinstance(data, np.ndarray):
                        data = data.astype(dtype)
                    else:
                        # 如果无法转换，创建默认数组
                        if target_shape is not None:
                            data = np.zeros(target_shape, dtype=dtype)
                        else:
                            data = np.array([], dtype=dtype)
                except:
                    # 转换失败，创建默认数组
                    if target_shape is not None:
                        data = np.zeros(target_shape, dtype=dtype)
                    else:
                        data = np.array([], dtype=dtype)
            else:
                # 已经是数值数组，直接转换类型
                data = data.astype(dtype)
        else:
            # 不是numpy数组，尝试转换
            try:
                data = np.array(data, dtype=dtype)
            except:
                if target_shape is not None:
                    data = np.zeros(target_shape, dtype=dtype)
                else:
                    data = np.array([], dtype=dtype)

        return data

    def __getitem__(self, idx):
        """获取指定索引的样本"""
        # 找到对应的场景和时间步
        scenario_idx = 0
        remaining_idx = idx

        while scenario_idx < len(self.scenarios):
            time_steps = len(self.scenarios[scenario_idx]['measurements'])
            valid_steps = max(0, time_steps - self.history_len)

            if remaining_idx < valid_steps:
                # 找到了对应的场景和时间步
                t = remaining_idx + self.history_len  # 当前时间步
                break

            remaining_idx -= valid_steps
            scenario_idx += 1

        # 获取场景数据
        scenario = self.scenarios[scenario_idx]
        true_trajectories = scenario['true_trajectories']
        measurements = scenario['measurements']

        num_targets = len(true_trajectories)

        # 构建轨迹历史
        tracks_history = np.zeros((num_targets, self.history_len * self.state_dim))

        # 获取历史数据
        for i in range(num_targets):
            for j in range(self.history_len):
                hist_t = t - self.history_len + j
                tracks_history[i, j * self.state_dim:(j + 1) * self.state_dim] = true_trajectories[i][hist_t]

        # 创建掩码并填充到最大轨迹数
        padded_tracks = np.zeros((self.max_tracks, self.history_len * self.state_dim))
        track_mask = np.zeros(self.max_tracks)

        actual_tracks = min(num_targets, self.max_tracks)
        padded_tracks[:actual_tracks] = tracks_history[:actual_tracks]
        track_mask[:actual_tracks] = 1

        # 获取当前时刻的量测
        current_measurements = measurements[t]

        # 安全转换measurements
        current_measurements = self._safe_array_conversion(
            current_measurements,
            target_shape=(0, self.state_dim)
        )

        # 如果量测只有位置信息，补充零速度维度
        if len(current_measurements) > 0 and current_measurements.shape[1] == 2 and self.state_dim == 4:
            current_measurements = np.pad(current_measurements,
                                          ((0, 0), (0, self.state_dim - 2)),
                                          mode='constant')

        # 填充量测数据到固定大小
        num_measurements = len(current_measurements)
        padded_measurements = np.zeros((self.max_measurements, self.state_dim))
        measurement_mask = np.zeros(self.max_measurements)

        # 填充真实量测
        actual_measurements = min(num_measurements, self.max_measurements)
        if actual_measurements > 0:
            padded_measurements[:actual_measurements] = current_measurements[:actual_measurements]
            measurement_mask[:actual_measurements] = 1  # 1表示真实量测

        # 构建关联矩阵
        if 'association_matrices' in scenario:
            # 使用预生成的关联矩阵
            association_matrix = scenario['association_matrices'][t]

            # 安全转换关联矩阵
            association_matrix = self._safe_array_conversion(
                association_matrix,
                target_shape=(self.max_tracks, self.max_measurements)
            )

            # 确保尺寸正确
            if association_matrix.shape != (self.max_tracks, self.max_measurements):
                temp_matrix = np.zeros((self.max_tracks, self.max_measurements))
                # 复制有效部分
                valid_tracks = min(association_matrix.shape[0], self.max_tracks)
                valid_meas = min(association_matrix.shape[1], self.max_measurements)
                temp_matrix[:valid_tracks, :valid_meas] = association_matrix[:valid_tracks, :valid_meas]
                association_matrix = temp_matrix
        else:
            # 如果没有预生成的关联矩阵，创建空关联矩阵
            association_matrix = np.zeros((self.max_tracks, self.max_measurements))

        # 确保所有数据都是数值类型
        padded_tracks = self._safe_array_conversion(padded_tracks)
        padded_measurements = self._safe_array_conversion(padded_measurements)
        track_mask = self._safe_array_conversion(track_mask)
        measurement_mask = self._safe_array_conversion(measurement_mask, dtype=bool)
        association_matrix = self._safe_array_conversion(association_matrix)

        return (
            torch.FloatTensor(padded_tracks),
            torch.FloatTensor(padded_measurements),
            torch.FloatTensor(track_mask),
            torch.BoolTensor(measurement_mask),
            torch.FloatTensor(association_matrix)
        )


# 训练函数
def train_model(train_data_path, val_data_path, model_save_dir,
                epochs=50, batch_size=16, lr=0.0001,
                history_len=4, state_dim=4, max_measurements=20, max_tracks=5,
                device='cuda'):
    """
    训练Transformer匹配模型

    参数:
    train_data_path -- 训练数据路径
    val_data_path -- 验证数据路径
    model_save_dir -- 模型保存目录
    epochs -- 训练轮数
    batch_size -- 批次大小
    lr -- 学习率
    history_len -- 历史轨迹长度
    state_dim -- 状态维度
    max_measurements -- 最大测量数
    max_tracks -- 最大轨迹数
    device -- 设备

    返回:
    matcher -- 训练好的匹配器
    history -- 训练历史
    """
    # 创建保存目录
    os.makedirs(model_save_dir, exist_ok=True)

    # 设置设备
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载数据集
    print(f"正在加载训练数据: {train_data_path}")
    train_dataset = MultiTargetTrackingDataset(
        train_data_path, history_len, state_dim, max_measurements, max_tracks
    )

    print(f"正在加载验证数据: {val_data_path}")
    val_dataset = MultiTargetTrackingDataset(
        val_data_path, history_len, state_dim, max_measurements, max_tracks
    )

    print(f"训练集大小: {len(train_dataset)}, 验证集大小: {len(val_dataset)}")

    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, drop_last=False
    )

    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, drop_last=False
    )

    # 初始化匹配器
    matcher = TransformerMatcherWithTraining(
        state_dim=state_dim,
        history_len=history_len,
        d_model=64,
        nhead=4,
        num_layers=2,
        dropout=0.1,
        max_measurements=max_measurements,
        max_tracks=max_tracks,
        device=device,
        learning_rate=lr
    )

    # 训练历史
    history = {
        'train_loss': [],
        'train_cls_loss': [],
        'train_reg_loss': [],
        'val_loss': [],
        'val_cls_loss': [],
        'val_reg_loss': [],
        'val_ap': []
    }

    # 最佳模型跟踪
    best_val_ap = 0.0

    # 开始训练
    print("\n开始训练...")
    for epoch in range(epochs):
        epoch_start = time.time()

        # 训练一个epoch
        train_loss = 0.0
        train_cls_loss = 0.0
        train_reg_loss = 0.0
        batch_count = 0

        for tracks_history, measurements, track_mask, measurement_mask, true_associations in tqdm(train_loader,
                                                                                                  desc=f"Epoch {epoch + 1}/{epochs}"):
            # 训练步骤
            loss_dict = matcher.train_step(
                tracks_history, measurements, track_mask, measurement_mask, true_associations
            )

            # 累积损失
            train_loss += loss_dict['total_loss']
            train_cls_loss += loss_dict['cls_loss']
            train_reg_loss += loss_dict['reg_loss']
            batch_count += 1

        # 计算平均损失
        train_loss /= batch_count
        train_cls_loss /= batch_count
        train_reg_loss /= batch_count

        # 验证
        val_metrics = matcher.evaluate(val_loader)

        # 更新历史
        history['train_loss'].append(train_loss)
        history['train_cls_loss'].append(train_cls_loss)
        history['train_reg_loss'].append(train_reg_loss)
        history['val_loss'].append(val_metrics['total_loss'])
        history['val_cls_loss'].append(val_metrics['cls_loss'])
        history['val_reg_loss'].append(val_metrics['reg_loss'])
        history['val_ap'].append(val_metrics['ap'])

        # 检查是否是最佳模型
        if val_metrics['ap'] > best_val_ap:
            best_val_ap = val_metrics['ap']
            matcher.save_model(os.path.join(model_save_dir, 'best_model.pt'))
            print(f"保存最佳模型 (AP={best_val_ap:.4f})")

        # 每5个epoch保存检查点
        if (epoch + 1) % 5 == 0:
            matcher.save_model(os.path.join(model_save_dir, f'checkpoint_epoch_{epoch + 1}.pt'))

        # 打印进度
        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch + 1}/{epochs} - 时间: {epoch_time:.2f}s")
        print(f"训练损失: {train_loss:.6f} (分类: {train_cls_loss:.6f}, 正则化: {train_reg_loss:.6f})")
        print(
            f"验证损失: {val_metrics['total_loss']:.6f} (分类: {val_metrics['cls_loss']:.6f}, 正则化: {val_metrics['reg_loss']:.6f})")
        print(f"验证AP: {val_metrics['ap']:.6f}")

    # 保存最终模型
    matcher.save_model(os.path.join(model_save_dir, 'final_model.pt'))

    # 保存训练历史
    np.save(os.path.join(model_save_dir, 'training_history.npy'), history)

    # 绘制训练历史
    plot_training_history(history, os.path.join(model_save_dir, 'training_history.png'))

    print(f"\n训练完成! 最佳验证AP: {best_val_ap:.6f}")
    return matcher, history


def plot_training_history(history, output_path):
    """绘制训练历史"""
    plt.figure(figsize=(15, 10))

    # 绘制损失
    plt.subplot(2, 1, 1)
    plt.plot(history['train_loss'], 'b-', label='训练损失')
    plt.plot(history['val_loss'], 'r-', label='验证损失')
    plt.title('训练和验证损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    # 绘制AP
    plt.subplot(2, 1, 2)
    plt.plot(history['val_ap'], 'g-', label='验证AP')
    plt.title('验证平均精度 (AP)')
    plt.xlabel('Epoch')
    plt.ylabel('AP')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def test_tracker(model_path, test_data_path, output_dir,
                 history_len=4, state_dim=4, max_measurements=20, max_tracks=5,
                 device='cuda'):
    """
    测试跟踪器性能

    参数:
    model_path -- 预训练模型路径
    test_data_path -- 测试数据路径
    output_dir -- 结果保存目录
    history_len -- 历史轨迹长度
    state_dim -- 状态维度
    max_measurements -- 最大测量数
    max_tracks -- 最大轨迹数
    device -- 设备

    返回:
    metrics -- 测试指标
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 设置设备
    device = torch.device(device if torch.cuda.is_available() else 'cpu')

    # 初始化匹配器并加载模型
    matcher = TransformerMatcherWithTraining(
        state_dim=state_dim,
        history_len=history_len,
        d_model=64,
        nhead=4,
        num_layers=2,
        dropout=0.1,
        max_measurements=max_measurements,
        max_tracks=max_tracks,
        device=device
    )
    matcher.load_model(model_path)

    # 降低score_threshold和增加max_miss_count
    # 初始化跟踪器（使用较低的关联阈值）
    tracker = KalmanTracker(
        matcher=matcher,
        history_len=history_len,
        score_threshold=0.2,  # 降低关联阈值从0.5到0.2
        max_miss_count=10  # 增加最大丢失次数从5到10
    )

    print(f"使用修改后的参数: score_threshold=0.2, max_miss_count=10")

    # 加载测试数据
    data = np.load(test_data_path, allow_pickle=True)
    true_trajectories = data['true_trajectories']
    measurements = data['measurements']

    # 选择部分数据进行测试
    num_scenarios = min(5, len(true_trajectories))

    # 跟踪指标
    all_metrics = []

    # 测试每个场景
    for scenario_idx in range(num_scenarios):
        print(f"\n测试场景 {scenario_idx + 1}/{num_scenarios}")

        # 获取场景数据
        scenario_tracks = true_trajectories[scenario_idx]
        scenario_measurements = measurements[scenario_idx]

        # 可视化场景和跟踪结果
        tracking_results = track_scenario(
            tracker, scenario_tracks, scenario_measurements, history_len
        )

        # 计算指标（使用较小的距离阈值）
        # 尝试用较小的距离阈值，可能更适合您的数据
        metrics = calculate_tracking_metrics(
            scenario_tracks, tracking_results, history_len, distance_threshold=80.0
        )

        # 保存指标
        metrics['scenario_id'] = scenario_idx
        all_metrics.append(metrics)

        # 可视化结果
        visualize_tracking_results(
            scenario_tracks, tracking_results, scenario_measurements,
            os.path.join(output_dir, f'scenario_{scenario_idx}_tracking.png')
        )

        # 打印场景指标
        print(f"场景 {scenario_idx} - MOTA: {metrics['mota']:.4f}, MOTP: {metrics['motp']:.4f}")

    # 计算平均指标
    avg_metrics = {
        'avg_mota': np.mean([m['mota'] for m in all_metrics]),
        'avg_motp': np.mean([m['motp'] for m in all_metrics]),
        'avg_precision': np.mean([m['precision'] for m in all_metrics]),
        'avg_recall': np.mean([m['recall'] for m in all_metrics]),
    }

    # 打印总体指标
    print("\n测试结果:")
    print(f"平均MOTA: {avg_metrics['avg_mota']:.4f}")
    print(f"平均MOTP: {avg_metrics['avg_motp']:.4f}")
    print(f"平均精确率: {avg_metrics['avg_precision']:.4f}")
    print(f"平均召回率: {avg_metrics['avg_recall']:.4f}")

    # 保存指标
    with open(os.path.join(output_dir, 'test_metrics.txt'), 'w') as f:
        f.write(f"平均MOTA: {avg_metrics['avg_mota']:.4f}\n")
        f.write(f"平均MOTP: {avg_metrics['avg_motp']:.4f}\n")
        f.write(f"平均精确率: {avg_metrics['avg_precision']:.4f}\n")
        f.write(f"平均召回率: {avg_metrics['avg_recall']:.4f}\n")

    return avg_metrics


def visualize_tracking_results(true_trajectories, tracking_results, measurements, output_path):
    """
    可视化跟踪结果

    参数:
    true_trajectories -- 真实轨迹列表
    tracking_results -- 跟踪结果列表
    measurements -- 测量列表
    output_path -- 输出路径
    """
    plt.figure(figsize=(14, 12))

    # 绘制真实轨迹
    for i, traj in enumerate(true_trajectories):
        plt.plot(traj[:, 0], traj[:, 1], '-', linewidth=2,
                 color=f'C{i}', alpha=0.7,
                 label=f'真实轨迹 {i + 1}' if i == 0 else f'真实轨迹 {i + 1}')

        # 标记起点和终点
        plt.plot(traj[0, 0], traj[0, 1], 'o', color=f'C{i}', markersize=8)
        plt.plot(traj[-1, 0], traj[-1, 1], '*', color=f'C{i}', markersize=10)

    # 构建跟踪轨迹
    all_tracks = {}  # track_id -> 轨迹点列表

    for result in tracking_results:
        states = result['states']
        ids = result['ids']

        for i, (state, track_id) in enumerate(zip(states, ids)):
            if track_id not in all_tracks:
                all_tracks[track_id] = []
            all_tracks[track_id].append(state[:2])  # 只保存位置

    # 绘制跟踪轨迹
    for track_id, points in all_tracks.items():
        if len(points) > 1:
            points = np.array(points)
            plt.plot(points[:, 0], points[:, 1], '--',
                     color=f'C{(track_id + 5) % 10}', linewidth=1.5, alpha=0.8,
                     label=f'跟踪轨迹 {track_id + 1}')

            # 标记轨迹起点和终点
            plt.plot(points[0, 0], points[0, 1], 'o', color=f'C{(track_id + 5) % 10}', markersize=8)
            plt.plot(points[-1, 0], points[-1, 1], '*', color=f'C{(track_id + 5) % 10}', markersize=10)

    # 绘制部分测量点
    meas_steps = max(1, len(tracking_results) // 10)  # 每N步绘制一次测量
    for t_idx in range(0, len(tracking_results), meas_steps):
        result = tracking_results[t_idx]
        meas = result['measurements']

        if len(meas) > 0:
            plt.scatter(meas[:, 0], meas[:, 1], marker='x', color='gray', alpha=0.4, s=30,
                        label='测量' if t_idx == 0 else None)

    # 绘制特定时间步的匹配线（选择中间的一个时间步）
    if len(tracking_results) > 0:
        mid_idx = len(tracking_results) // 2
        result = tracking_results[mid_idx]
        meas = result['measurements']
        states = result['states']

        if len(states) > 0 and len(meas) > 0:
            # 为每个轨迹找到最近的测量
            for i, state in enumerate(states):
                distances = [np.sqrt(np.sum((state[:2] - m[:2]) ** 2)) for m in meas]
                if distances:
                    nearest_idx = np.argmin(distances)
                    min_dist = distances[nearest_idx]
                    # 只绘制距离在阈值内的匹配线
                    if min_dist < 30.0:
                        plt.plot([state[0], meas[nearest_idx, 0]],
                                 [state[1], meas[nearest_idx, 1]],
                                 'k:', alpha=0.5)

    plt.title('多目标跟踪结果', fontsize=16)
    plt.xlabel('X 位置', fontsize=14)
    plt.ylabel('Y 位置', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(loc='upper right', bbox_to_anchor=(1.15, 1))

    # 添加详细统计信息
    info_text = (
        f"真实轨迹数: {len(true_trajectories)}\n"
        f"跟踪轨迹数: {len(all_tracks)}\n"
        f"时间步数: {len(tracking_results)}"
    )
    plt.figtext(0.02, 0.02, info_text, fontsize=12)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


# 添加模型参数分析函数
def analyze_model_parameters():
    """分析模型参数，帮助调试"""
    print("\n分析模型参数:")

    # 分析 TransformerMatcher 的评分网络
    model = TransformerMatcher()

    # 检查评分网络的输出范围
    print("\n评分网络最后一层权重分析:")
    last_layer = model.score_network[-1]
    weight_stats = {
        'mean': last_layer.weight.mean().item(),
        'std': last_layer.weight.std().item(),
        'min': last_layer.weight.min().item(),
        'max': last_layer.weight.max().item()
    }
    print(f"权重统计: {weight_stats}")

    bias = last_layer.bias.item()
    print(f"偏置: {bias}")

    # 分析典型输入的输出范围
    print("\n评分网络输出范围分析:")
    # 创建随机输入
    batch_size = 5
    input_size = 64 * 2  # d_model * 2

    # 创建不同相似度级别的输入
    similar_input = torch.randn(batch_size, input_size) * 0.1 + 0.9  # 高度相似
    random_input = torch.randn(batch_size, input_size)  # 随机（中等相似度）
    dissimilar_input = torch.randn(batch_size, input_size) * 0.1 - 0.9  # 高度不相似

    # 前向传播
    with torch.no_grad():
        # 只使用评分网络
        similar_scores = torch.sigmoid(model.score_network(similar_input))
        random_scores = torch.sigmoid(model.score_network(random_input))
        dissimilar_scores = torch.sigmoid(model.score_network(dissimilar_input))

    # 打印结果
    print(f"高度相似输入的分数: {similar_scores.mean().item():.4f} ± {similar_scores.std().item():.4f}")
    print(f"随机输入的分数: {random_scores.mean().item():.4f} ± {random_scores.std().item():.4f}")
    print(f"高度不相似输入的分数: {dissimilar_scores.mean().item():.4f} ± {dissimilar_scores.std().item():.4f}")

    # 计算sigmoid函数的输出范围
    x = torch.linspace(-10, 10, 100)
    y = torch.sigmoid(x)

    print(f"\nSigmoid函数在[-10, 10]范围内的输出范围: [{y.min().item():.6f}, {y.max().item():.6f}]")
    print(f"当x={bias}时（网络偏置）, sigmoid(x)={torch.sigmoid(torch.tensor(bias)).item():.6f}")

    # 分析Kalman滤波器参数
    print("\nKalman滤波器参数分析:")
    kf = KalmanFilter()
    print(f"状态转移矩阵 F:\n{kf.F}")
    print(f"过程噪声协方差 Q:\n{kf.Q}")
    print(f"观测矩阵 H:\n{kf.H}")
    print(f"测量噪声协方差 R:\n{kf.R}")

    # 推荐参数
    print("\n推荐参数设置:")
    print("1. 降低关联分数阈值 (score_threshold): 0.2")
    print("2. 根据数据分布调整距离阈值 (distance_threshold): 使用距离分布的90%分位数")
    print("3. 增加最大丢失计数 (max_miss_count): 10")
    print("4. 调整卡尔曼滤波器噪声参数:")
    print("   - 如果轨迹过于平滑: 增加过程噪声 process_noise_std")
    print("   - 如果轨迹过于抖动: 增加测量噪声 measurement_noise_std")


# 在main.py的main函数中添加调用
def main():
    """主函数，用于训练和测试"""
    # 设置路径
    train_data_path = 'dense_crossing_datasets/dense_crossing_train.npz'
    val_data_path = 'dense_crossing_datasets/dense_crossing_val.npz'
    test_data_path = 'dense_crossing_datasets/dense_crossing_test.npz'
    model_save_dir = 'models/'
    results_dir = 'results/tracking'

    # 确保输出目录存在
    os.makedirs(model_save_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    # 训练配置
    config = {
        'history_len': 4,
        'state_dim': 4,
        'max_measurements': 20,
        'max_tracks': 5,
        'batch_size': 32,
        'epochs': 50,
        'lr': 0.0001,
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }

    # 分析模型参数（调试专用）
    analyze_model_parameters()

    # 训练模式
    train_mode = False  # 关闭训练以便快速测试

    if train_mode:
        # 训练模型
        print("开始训练模型...")
        matcher, history = train_model(
            train_data_path=train_data_path,
            val_data_path=val_data_path,
            model_save_dir=model_save_dir,
            epochs=config['epochs'],
            batch_size=config['batch_size'],
            lr=config['lr'],
            history_len=config['history_len'],
            state_dim=config['state_dim'],
            max_measurements=config['max_measurements'],
            max_tracks=config['max_tracks'],
            device=config['device']
        )

    # 测试模式
    test_mode = True

    if test_mode:
        # 测试跟踪器
        print("\n开始测试跟踪器...")
        model_path = os.path.join(model_save_dir, 'final_model.pt')
        metrics = test_tracker(
            model_path=model_path,
            test_data_path=test_data_path,
            output_dir=results_dir,
            history_len=config['history_len'],
            state_dim=config['state_dim'],
            max_measurements=config['max_measurements'],
            max_tracks=config['max_tracks'],
            device=config['device']
        )

    print("\n所有任务完成!")


if __name__ == "__main__":
    main()