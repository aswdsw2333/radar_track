import os
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from pylab import mpl

from TransformerDA import TransformerMatcherWithTraining
from Tracker import KalmanTracker
from utils import calculate_tracking_metrics, track_scenario

# 设置绘图字体
mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei']
mpl.rcParams['axes.unicode_minus'] = False


class MultiTargetTrackingDataset(Dataset):
    """多目标跟踪数据集 (保持原样，完美适配新网络的Mask需求)"""

    def __init__(self, data_path, history_len=4, state_dim=4, max_measurements=20, max_tracks=5):
        self.data = np.load(data_path, allow_pickle=True)
        self.history_len = history_len
        self.state_dim = state_dim
        self.max_measurements = max_measurements
        self.max_tracks = max_tracks

        true_trajectories = self.data['true_trajectories']
        measurements = self.data['measurements']
        association_matrices = self.data.get('association_matrices', None)

        self.scenarios = []
        for i in range(len(true_trajectories)):
            scenario_data = {
                'true_trajectories': true_trajectories[i],
                'measurements': measurements[i]
            }
            if association_matrices is not None:
                scenario_data['association_matrices'] = association_matrices[i]
            self.scenarios.append(scenario_data)

        # ★ 修复：预计算 (scenario_idx, t) 索引表，消除 while 循环越界隐患
        self.index_map = []
        for sc_idx, sc in enumerate(self.scenarios):
            n_frames = len(sc['measurements'])
            for t in range(self.history_len, n_frames):
                self.index_map.append((sc_idx, t))

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        # ★ 修复：用预计算的索引表，O(1) 查询
        if idx >= len(self.index_map):
            raise IndexError(f"索引 {idx} 超出数据集长度 {len(self.index_map)}")
        scenario_idx, t = self.index_map[idx]

        scenario = self.scenarios[scenario_idx]
        true_trajectories = scenario['true_trajectories']
        measurements = scenario['measurements']
        num_targets = len(true_trajectories)

        # 1. 提取并填充轨迹历史
        padded_tracks = np.zeros((self.max_tracks, self.history_len * self.state_dim))
        track_mask = np.zeros(self.max_tracks)
        actual_tracks = min(num_targets, self.max_tracks)

        for i in range(actual_tracks):
            for j in range(self.history_len):
                hist_t = t - self.history_len + j
                padded_tracks[i, j * self.state_dim:(j + 1) * self.state_dim] = true_trajectories[i][hist_t]
        track_mask[:actual_tracks] = 1

        # 2. 提取并填充量测
        current_measurements = np.array(measurements[t]) if len(measurements[t]) > 0 else np.zeros((0, self.state_dim))
        if current_measurements.shape[1] == 2 and self.state_dim == 4:
            current_measurements = np.pad(current_measurements, ((0, 0), (0, 2)), mode='constant')

        num_meas = len(current_measurements)
        padded_measurements = np.zeros((self.max_measurements, self.state_dim))
        measurement_mask = np.zeros(self.max_measurements)

        actual_meas = min(num_meas, self.max_measurements)
        if actual_meas > 0:
            padded_measurements[:actual_meas] = current_measurements[:actual_meas]
            measurement_mask[:actual_meas] = 1

        # 3. 关联矩阵 (Ground Truth)
        assoc_matrix = np.zeros((self.max_tracks, self.max_measurements))
        if 'association_matrices' in scenario:
            raw_assoc = np.array(scenario['association_matrices'][t])
            v_t, v_m = min(raw_assoc.shape[0], self.max_tracks), min(raw_assoc.shape[1], self.max_measurements)
            assoc_matrix[:v_t, :v_m] = raw_assoc[:v_t, :v_m]

        return (torch.FloatTensor(padded_tracks), torch.FloatTensor(padded_measurements),
                torch.FloatTensor(track_mask), torch.BoolTensor(measurement_mask),
                torch.FloatTensor(assoc_matrix))


def train_model(train_path, val_path, save_dir, config):
    """训练 Sinkhorn Transformer"""
    os.makedirs(save_dir, exist_ok=True)

    train_loader = DataLoader(MultiTargetTrackingDataset(train_path, **config['data']),
                              batch_size=config['batch_size'], shuffle=True)
    val_loader = DataLoader(MultiTargetTrackingDataset(val_path, **config['data']),
                            batch_size=config['batch_size'], shuffle=False)

    matcher = TransformerMatcherWithTraining(device=config['device'], **config['model'])

    best_ap = 0.0
    print(f"\n🚀 开始训练 (设备: {config['device']}, Epochs: {config['epochs']})")

    for epoch in range(config['epochs']):
        # Train
        train_loss = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{config['epochs']}"):
            loss_dict = matcher.train_step(*batch)
            train_loss += loss_dict['total_loss']

        # Eval
        val_metrics = matcher.evaluate(val_loader)

        print(f"Epoch {epoch + 1} | Train NLL: {train_loss / len(train_loader):.4f} | "
              f"Val NLL: {val_metrics['total_loss']:.4f} | Val AP: {val_metrics['ap']:.4f}")

        # Save Best
        if val_metrics['ap'] > best_ap:
            best_ap = val_metrics['ap']
            matcher.save_model(os.path.join(save_dir, 'best_model.pt'))
            print("🌟 保存最佳模型！")

    matcher.save_model(os.path.join(save_dir, 'final_model.pt'))
    print("✅ 训练完成！")
    return matcher


def test_tracker(model_path, test_path, save_dir, config):
    """测试带有生命周期管理的跟踪器"""
    os.makedirs(save_dir, exist_ok=True)

    # 初始化模型与跟踪器
    matcher = TransformerMatcherWithTraining(device=config['device'], **config['model'])
    matcher.load_model(model_path)

    tracker = KalmanTracker(matcher=matcher, history_len=config['data']['history_len'],
                            score_threshold=0.3, max_miss_count=5)

    data = np.load(test_path, allow_pickle=True)
    num_scenarios = min(5, len(data['true_trajectories']))
    all_metrics = []

    print("\n🕵️ 开始测试跟踪器...")
    for i in range(num_scenarios):
        true_traj = data['true_trajectories'][i]
        meas = data['measurements'][i]

        # 运行跟踪 (Tracker内部已经屏蔽了杂波，输出非常干净)
        results = track_scenario(tracker, true_traj, meas, config['data']['history_len'])

        # 计算指标 (放宽一点评价距离阈值)
        metrics = calculate_tracking_metrics(true_traj, results, config['data']['history_len'], distance_threshold=50.0)
        all_metrics.append(metrics)

        # 画图
        visualize_tracking_results(true_traj, results, meas, os.path.join(save_dir, f'scenario_{i}.png'))
        print(
            f"场景 {i} | MOTA: {metrics['mota']:.4f} | MOTP: {metrics['motp']:.4f} | Prec: {metrics['precision']:.4f} | Rec: {metrics['recall']:.4f}")

    print("\n📊 总体测试指标:")
    print(f"平均 MOTA: {np.mean([m['mota'] for m in all_metrics]):.4f}")
    print(f"平均 精确率: {np.mean([m['precision'] for m in all_metrics]):.4f}")
    print(f"平均 召回率: {np.mean([m['recall'] for m in all_metrics]):.4f}")


def visualize_tracking_results(true_trajectories, tracking_results, measurements, output_path):
    """精简版可视化，更清晰地展示去杂波效果"""
    plt.figure(figsize=(10, 8))

    # 画真实轨迹
    for i, traj in enumerate(true_trajectories):
        plt.plot(traj[:, 0], traj[:, 1], '-', color=f'C{i}', alpha=0.5, linewidth=3)
        plt.scatter(traj[0, 0], traj[0, 1], marker='o', color=f'C{i}')

    # 画跟踪结果
    track_dict = {}
    for res in tracking_results:
        for state, tid in zip(res['states'], res['ids']):
            track_dict.setdefault(tid, []).append(state[:2])

    for tid, pts in track_dict.items():
        pts = np.array(pts)
        if len(pts) > 1:
            plt.plot(pts[:, 0], pts[:, 1], '--', color='black', linewidth=1.5)

    # 画少部分量测 (背景杂波)
    for t in range(len(measurements)):
        if len(measurements[t]) > 0:
            meas = np.array(measurements[t])
            plt.scatter(meas[:, 0], meas[:, 1], c='dimgray', alpha=0.7, s=15, marker='x')

    plt.title("网络筛选与生命周期管理后的跟踪结果 (黑虚线为输出轨迹)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    # 配置字典集中管理，告别臃肿传参
    CONFIG = {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'epochs': 15,
        'batch_size': 32,
        'data': {
            'history_len': 4,
            'state_dim': 4,
            'max_measurements': 20,
            'max_tracks': 5,
        },
        'model': {
            'history_len': 4,
            'state_dim': 4,
            'max_measurements': 20,
            'max_tracks': 5,
            'd_model': 64,
            'num_layers': 2,
            'bidirectional': True,  # ← 新增：双向交叉注意力
            'use_gru': True,  # ← 新增：GRU 编码器
            'learning_rate': 0.001,
        }
    }

    PATHS = {
        'train': 'nonlinear_datasets/nonlinear_train.npz',
        'val': 'nonlinear_datasets/nonlinear_val.npz',
        'test': 'nonlinear_datasets/nonlinear_test.npz',
        'model_dir': 'models/nonlinear_v1',
        'result_dir': 'results/tracking'
    }

    # 是否需要训练？
    TRAIN_MODE = False
    if TRAIN_MODE:
        train_model(PATHS['train'], PATHS['val'], PATHS['model_dir'], CONFIG)

    # 测试评估
    test_tracker(os.path.join(PATHS['model_dir'], 'best_model.pt'), PATHS['test'], PATHS['result_dir'], CONFIG)