import numpy as np
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
from pylab import mpl

mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei']
mpl.rcParams['axes.unicode_minus'] = False


class DenseCrossingMultiTargetTrackingDataGenerator:
    """修改后的多目标跟踪数据生成器，增加目标交叉密度"""

    def __init__(self,
                 num_scenarios=200,
                 num_targets_per_scenario=5,
                 scenario_length=100,
                 state_dim=4,
                 measurement_dim=2,
                 area_size=(2000, 2000),
                 max_speed=5,
                 position_noise_std=2.0,
                 measurement_noise_std=10.0,
                 false_detection_rate=0.2,
                 detection_probability=0.95,
                 history_len=4,
                 max_measurements=20,
                 seed=42):

        self.num_scenarios = num_scenarios
        self.num_targets_per_scenario = num_targets_per_scenario
        self.scenario_length = scenario_length
        self.state_dim = state_dim
        self.measurement_dim = measurement_dim
        self.area_size = area_size
        self.max_speed = max_speed
        self.position_noise_std = position_noise_std
        self.measurement_noise_std = measurement_noise_std
        self.false_detection_rate = false_detection_rate
        self.detection_probability = detection_probability
        self.history_len = history_len
        self.max_measurements = max_measurements

        np.random.seed(seed)

        # 增加交叉场景的比例
        self.scenario_types = {
            'normal': 0.1,
            'simple_missing': 0.1,
            'dense_crossing': 0.5,  # 增加密集交叉场景
            'converging': 0.3,      # 增加汇聚场景
        }

    def generate_trajectory(self, scenario_type='normal', center_point=None, target_idx=0, total_targets=1):
        """生成单个轨迹，支持不同的交叉模式"""
        padding = self.max_speed * self.scenario_length * 0.1

        if scenario_type == 'dense_crossing':
            return self._generate_crossing_trajectory(padding)
        elif scenario_type == 'converging':
            if center_point is None:
                center_point = np.array([self.area_size[0] / 2, self.area_size[1] / 2])
            return self._generate_converging_trajectory(center_point, target_idx, total_targets, padding)
        else:
            return self._generate_enhanced_normal_trajectory(padding)

    def _generate_crossing_trajectory(self, padding):
        """生成交叉轨迹：从边缘开始，朝向对面区域"""
        edge = np.random.choice(['top', 'bottom', 'left', 'right'])

        if edge == 'top':
            start_pos = np.array([
                np.random.uniform(padding, self.area_size[0] - padding),
                np.random.uniform(0, padding)
            ])
            target_region = np.array([
                np.random.uniform(padding, self.area_size[0] - padding),
                np.random.uniform(self.area_size[1] - padding, self.area_size[1])
            ])
        elif edge == 'bottom':
            start_pos = np.array([
                np.random.uniform(padding, self.area_size[0] - padding),
                np.random.uniform(self.area_size[1] - padding, self.area_size[1])
            ])
            target_region = np.array([
                np.random.uniform(padding, self.area_size[0] - padding),
                np.random.uniform(0, padding)
            ])
        elif edge == 'left':
            start_pos = np.array([
                np.random.uniform(0, padding),
                np.random.uniform(padding, self.area_size[1] - padding)
            ])
            target_region = np.array([
                np.random.uniform(self.area_size[0] - padding, self.area_size[0]),
                np.random.uniform(padding, self.area_size[1] - padding)
            ])
        else:  # right
            start_pos = np.array([
                np.random.uniform(self.area_size[0] - padding, self.area_size[0]),
                np.random.uniform(padding, self.area_size[1] - padding)
            ])
            target_region = np.array([
                np.random.uniform(0, padding),
                np.random.uniform(padding, self.area_size[1] - padding)
            ])

        direction = target_region - start_pos
        direction = direction / np.linalg.norm(direction)

        speed = np.random.uniform(self.max_speed * 0.7, self.max_speed)
        initial_velocity = direction * speed

        return self._simulate_trajectory(start_pos, initial_velocity)

    def _generate_converging_trajectory(self, center_point, target_idx, total_targets, padding):
        """生成汇聚轨迹：多个目标朝向同一中心点"""
        angle = 2 * np.pi * target_idx / total_targets + np.random.normal(0, 0.2)
        radius = min(self.area_size) * 0.4

        start_pos = center_point + radius * np.array([np.cos(angle), np.sin(angle)])
        start_pos = np.clip(start_pos, [padding, padding],
                            [self.area_size[0] - padding, self.area_size[1] - padding])

        direction = center_point - start_pos
        if np.linalg.norm(direction) > 0:
            direction = direction / np.linalg.norm(direction)
        else:
            direction = np.random.uniform(-1, 1, 2)
            direction = direction / np.linalg.norm(direction)

        speed = np.random.uniform(self.max_speed * 0.5, self.max_speed * 0.8)
        initial_velocity = direction * speed

        return self._simulate_trajectory(start_pos, initial_velocity)

    def _generate_enhanced_normal_trajectory(self, padding):
        """增强的普通轨迹，增加交叉概率"""
        if np.random.random() < 0.7:  # 增加相向运动概率
            side = np.random.choice(['horizontal', 'vertical'])
            if side == 'horizontal':
                if np.random.random() < 0.5:
                    start_x = np.random.uniform(0, self.area_size[0] * 0.3)
                    vel_x = np.random.uniform(self.max_speed * 0.5, self.max_speed)
                else:
                    start_x = np.random.uniform(self.area_size[0] * 0.7, self.area_size[0])
                    vel_x = np.random.uniform(-self.max_speed, -self.max_speed * 0.5)

                start_pos = np.array([start_x, np.random.uniform(padding, self.area_size[1] - padding)])
                initial_velocity = np.array([vel_x, np.random.uniform(-self.max_speed * 0.3, self.max_speed * 0.3)])
            else:
                if np.random.random() < 0.5:
                    start_y = np.random.uniform(0, self.area_size[1] * 0.3)
                    vel_y = np.random.uniform(self.max_speed * 0.5, self.max_speed)
                else:
                    start_y = np.random.uniform(self.area_size[1] * 0.7, self.area_size[1])
                    vel_y = np.random.uniform(-self.max_speed, -self.max_speed * 0.5)

                start_pos = np.array([np.random.uniform(padding, self.area_size[0] - padding), start_y])
                initial_velocity = np.array([np.random.uniform(-self.max_speed * 0.3, self.max_speed * 0.3), vel_y])
        else:
            start_pos = np.random.uniform(
                [padding, padding],
                [self.area_size[0] - padding, self.area_size[1] - padding]
            )
            initial_velocity = np.random.uniform(
                [-self.max_speed, -self.max_speed],
                [self.max_speed, self.max_speed]
            )

        return self._simulate_trajectory(start_pos, initial_velocity)

    def _simulate_trajectory(self, start_pos, initial_velocity):
        """简化的轨迹模拟，直线运动"""
        dt = 1.0
        A = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])

        initial_state = np.concatenate([start_pos, initial_velocity])

        true_trajectory = np.zeros((self.scenario_length, self.state_dim))
        noisy_trajectory = np.zeros((self.scenario_length, self.state_dim))

        true_trajectory[0] = initial_state
        noisy_trajectory[0] = initial_state

        for t in range(1, self.scenario_length):
            # 直线运动
            true_trajectory[t] = A @ true_trajectory[t - 1]

            # 生成带噪声的轨迹
            process_noise = np.random.normal(0, self.position_noise_std, self.state_dim)
            process_noise[2:] *= 0.1
            noisy_trajectory[t] = A @ noisy_trajectory[t - 1] + process_noise

        return true_trajectory, noisy_trajectory

    def generate_measurements_with_pattern(self, true_trajectories, detection_pattern=None):
        """生成测量值，修复数据结构问题"""
        num_targets = len(true_trajectories)
        measurements = []
        labels = []

        if detection_pattern is None:
            detection_pattern = np.random.random((self.scenario_length, num_targets)) < self.detection_probability

        for t in range(self.scenario_length):
            time_measurements = []
            time_labels = []

            # 真实检测
            for i in range(num_targets):
                if detection_pattern[t, i]:
                    target_pos = true_trajectories[i][t, :self.measurement_dim]
                    noisy_measurement = target_pos + np.random.normal(
                        0, self.measurement_noise_std, self.measurement_dim
                    )
                    time_measurements.append(noisy_measurement)
                    time_labels.append(1)

            # 虚假检测
            base_false_rate = self.false_detection_rate

            if len(time_measurements) > 0:
                positions = np.array([m for m in time_measurements])
                if len(positions) > 1:
                    avg_distance = np.mean([np.linalg.norm(positions[i] - positions[j])
                                            for i in range(len(positions))
                                            for j in range(i + 1, len(positions))])
                    if avg_distance < 200:
                        base_false_rate *= 1.5

            num_false = int(np.round(num_targets * base_false_rate))
            for _ in range(num_false):
                false_pos = np.random.uniform(
                    [0, 0],
                    [self.area_size[0], self.area_size[1]],
                    self.measurement_dim
                )
                time_measurements.append(false_pos)
                time_labels.append(0)

            if time_measurements:
                time_measurements = np.array(time_measurements)
                time_labels = np.array(time_labels)

                if len(time_measurements) > self.max_measurements:
                    real_indices = np.where(time_labels == 1)[0]
                    false_indices = np.where(time_labels == 0)[0]

                    if len(real_indices) > self.max_measurements:
                        selected_indices = np.random.choice(
                            real_indices, self.max_measurements, replace=False)
                    else:
                        remaining = self.max_measurements - len(real_indices)
                        if remaining > 0 and len(false_indices) > 0:
                            selected_false = np.random.choice(
                                false_indices,
                                min(remaining, len(false_indices)),
                                replace=False
                            )
                            selected_indices = np.concatenate([real_indices, selected_false])
                        else:
                            selected_indices = real_indices

                    time_measurements = time_measurements[selected_indices]
                    time_labels = time_labels[selected_indices]
            else:
                time_measurements = np.zeros((0, self.measurement_dim))
                time_labels = np.zeros(0, dtype=int)

            if time_measurements.shape[1] == 2 and self.state_dim == 4:
                padded_measurements = np.zeros((time_measurements.shape[0], 4))
                padded_measurements[:, :2] = time_measurements
                time_measurements = padded_measurements

            measurements.append(time_measurements)
            labels.append(time_labels)

        return measurements, labels, detection_pattern

    def generate_simple_missing_pattern(self, num_targets, scenario_length):
        """生成简单的漏检模式"""
        detection_pattern = np.ones((scenario_length, num_targets), dtype=bool)
        total_detections = scenario_length * num_targets
        missing_count = int(total_detections * 0.05)

        flat_indices = np.random.choice(total_detections, missing_count, replace=False)

        for idx in flat_indices:
            t = idx // num_targets
            target = idx % num_targets
            detection_pattern[t, target] = False

        return detection_pattern

    def generate_association_matrices(self, true_trajectories, measurements, detection_pattern=None):
        """生成关联矩阵"""
        num_targets = len(true_trajectories)
        num_timesteps = len(measurements)
        association_matrices = []

        for t in range(num_timesteps):
            assoc_matrix = np.zeros((num_targets, self.max_measurements))

            current_measurements = measurements[t]
            num_measurements = len(current_measurements)

            if num_measurements == 0:
                association_matrices.append(assoc_matrix)
                continue

            distance_matrix = np.zeros((num_targets, num_measurements))
            for i in range(num_targets):
                target_pos = true_trajectories[i][t, :2]
                for j in range(num_measurements):
                    meas_pos = current_measurements[j, :2]
                    distance_matrix[i, j] = np.sqrt(np.sum((target_pos - meas_pos) ** 2))

            threshold = 50.0

            if detection_pattern is not None:
                for i in range(num_targets):
                    if not detection_pattern[t, i]:
                        continue

                    if num_measurements > 0:
                        min_idx = np.argmin(distance_matrix[i, :])
                        min_dist = distance_matrix[i, min_idx]

                        if min_dist < threshold and min_idx < self.max_measurements:
                            assoc_matrix[i, min_idx] = 1.0
            else:
                for i in range(num_targets):
                    if num_measurements > 0:
                        min_idx = np.argmin(distance_matrix[i, :])
                        min_dist = distance_matrix[i, min_idx]

                        if min_dist < threshold and min_idx < self.max_measurements:
                            assoc_matrix[i, min_idx] = 1.0

            association_matrices.append(assoc_matrix)

        return association_matrices

    def generate_dataset(self):
        """生成完整的数据集"""
        true_trajectories_all = []
        noisy_trajectories_all = []
        measurements_all = []
        labels_all = []
        detection_patterns_all = []

        print(f"正在生成 {self.num_scenarios} 个场景，每个场景 {self.num_targets_per_scenario} 个目标...")

        scenario_counts = {}
        total_scenarios = 0

        for scenario_type, proportion in self.scenario_types.items():
            count = int(self.num_scenarios * proportion)
            scenario_counts[scenario_type] = count
            total_scenarios += count

        if total_scenarios < self.num_scenarios:
            scenario_counts['normal'] += (self.num_scenarios - total_scenarios)

        for scenario_type, count in scenario_counts.items():
            for scenario_idx in tqdm(range(count), desc=f"生成{scenario_type}场景"):
                num_targets = self.num_targets_per_scenario
                true_trajectories_scenario = []
                noisy_trajectories_scenario = []

                center_point = None
                if scenario_type == 'converging':
                    center_point = np.array([
                        np.random.uniform(self.area_size[0] * 0.3, self.area_size[0] * 0.7),
                        np.random.uniform(self.area_size[1] * 0.3, self.area_size[1] * 0.7)
                    ])

                for target_idx in range(num_targets):
                    true_traj, noisy_traj = self.generate_trajectory(
                        scenario_type=scenario_type,
                        center_point=center_point,
                        target_idx=target_idx,
                        total_targets=num_targets
                    )
                    true_trajectories_scenario.append(true_traj)
                    noisy_trajectories_scenario.append(noisy_traj)

                if scenario_type == 'normal':
                    detection_pattern = np.random.random(
                        (self.scenario_length, num_targets)) < self.detection_probability
                elif scenario_type == 'simple_missing':
                    detection_pattern = self.generate_simple_missing_pattern(
                        num_targets, self.scenario_length
                    )
                elif scenario_type in ['dense_crossing', 'converging']:
                    detection_pattern = np.random.random(
                        (self.scenario_length, num_targets)) < (self.detection_probability * 0.9)

                measurements, labels, _ = self.generate_measurements_with_pattern(
                    true_trajectories_scenario, detection_pattern
                )

                true_trajectories_all.append(true_trajectories_scenario)
                noisy_trajectories_all.append(noisy_trajectories_scenario)
                measurements_all.append(measurements)
                labels_all.append(labels)
                detection_patterns_all.append(detection_pattern)

        association_matrices_all = []
        print("生成关联矩阵...")
        for i in tqdm(range(len(true_trajectories_all))):
            association_matrices = self.generate_association_matrices(
                true_trajectories_all[i],
                measurements_all[i],
                detection_patterns_all[i]
            )
            association_matrices_all.append(association_matrices)

        data = {
            'true_trajectories': true_trajectories_all,
            'noisy_trajectories': noisy_trajectories_all,
            'measurements': measurements_all,
            'labels': labels_all,
            'association_matrices': association_matrices_all,
            'detection_patterns': detection_patterns_all
        }

        return data

    def split_dataset(self, data, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2):
        """将数据集分割为训练集、验证集和测试集"""
        assert np.isclose(train_ratio + val_ratio + test_ratio, 1.0), "比例之和必须为1"

        num_scenarios = len(data['true_trajectories'])
        indices = np.random.permutation(num_scenarios)

        train_size = int(num_scenarios * train_ratio)
        val_size = int(num_scenarios * val_ratio)

        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size + val_size]
        test_indices = indices[train_size + val_size:]

        splits = []
        for indices_set in [train_indices, val_indices, test_indices]:
            split_data = {
                'true_trajectories': [data['true_trajectories'][i] for i in indices_set],
                'noisy_trajectories': [data['noisy_trajectories'][i] for i in indices_set],
                'measurements': [data['measurements'][i] for i in indices_set],
                'labels': [data['labels'][i] for i in indices_set],
                'association_matrices': [data['association_matrices'][i] for i in indices_set],
                'detection_patterns': [data['detection_patterns'][i] for i in
                                       indices_set] if 'detection_patterns' in data else []
            }
            splits.append(split_data)

        return splits[0], splits[1], splits[2]

    def save_dataset(self, data, filename):
        """修复的保存函数，处理不规则数据结构"""
        print(f"保存数据集到 {filename}...")

        save_data = {}

        for key, value in data.items():
            if key in ['measurements', 'labels']:
                print(f"处理 {key} (不规则数据)...")
                save_data[key] = np.array(value, dtype=object)
            elif key == 'association_matrices':
                print(f"处理 {key}...")
                save_data[key] = np.array(value, dtype=object)
            else:
                print(f"处理 {key}...")
                try:
                    save_data[key] = np.array(value)
                except ValueError:
                    save_data[key] = np.array(value, dtype=object)

        try:
            np.savez_compressed(filename, **save_data)
            print(f"✅ 数据集已成功保存至 {filename}")
        except Exception as e:
            print(f"❌ 保存失败: {e}")
            import pickle
            pickle_filename = filename.replace('.npz', '.pkl')
            try:
                with open(pickle_filename, 'wb') as f:
                    pickle.dump(data, f)
                print(f"✅ 使用pickle格式保存至 {pickle_filename}")
            except Exception as e2:
                print(f"❌ pickle保存也失败: {e2}")

    def verify_dataset(self, filename):
        """验证保存的数据集"""
        print(f"验证数据集 {filename}...")

        try:
            data = np.load(filename, allow_pickle=True)
            print(f"✅ 文件加载成功")
            print(f"包含的键: {list(data.keys())}")

            for key in data.keys():
                value = data[key]
                print(f"  {key}: 类型={type(value)}, 长度={len(value)}")

                if len(value) > 0:
                    first_item = value[0]
                    if hasattr(first_item, 'shape'):
                        print(f"    第一个元素形状: {first_item.shape}")
                    elif hasattr(first_item, '__len__'):
                        print(f"    第一个元素长度: {len(first_item)}")

            return True

        except Exception as e:
            print(f"❌ 验证失败: {e}")
            return False

    def visualize_scenario(self, scenario_idx, data, show_measurements=True,
                           show_associations=True, save_path=None):
        """可视化场景"""
        true_trajectories = data['true_trajectories'][scenario_idx]
        noisy_trajectories = data['noisy_trajectories'][scenario_idx]

        plt.figure(figsize=(12, 10))

        colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray']

        for i, traj in enumerate(true_trajectories):
            color = colors[i % len(colors)]
            plt.plot(traj[:, 0], traj[:, 1], '-', linewidth=2, color=color,
                     label=f'真实轨迹 {i + 1}')
            plt.scatter(traj[0, 0], traj[0, 1], marker='o', s=100, color=color, edgecolor='black')
            plt.scatter(traj[-1, 0], traj[-1, 1], marker='s', s=100, color=color, edgecolor='black')

        for i, traj in enumerate(noisy_trajectories):
            color = colors[i % len(colors)]
            plt.plot(traj[:, 0], traj[:, 1], '--', linewidth=1, color=color, alpha=0.7)

        if show_measurements and 'measurements' in data:
            measurements = data['measurements'][scenario_idx]
            labels = data['labels'][scenario_idx]

            vis_timesteps = min(20, len(measurements))
            step = max(1, len(measurements) // vis_timesteps)

            for t in range(0, len(measurements), step):
                if len(measurements[t]) > 0:
                    true_detections = []
                    false_detections = []

                    for m_idx, meas in enumerate(measurements[t]):
                        if m_idx < len(labels[t]) and labels[t][m_idx] == 1:
                            true_detections.append(meas)
                        else:
                            false_detections.append(meas)

                    if true_detections:
                        true_detections = np.array(true_detections)
                        plt.scatter(true_detections[:, 0], true_detections[:, 1],
                                    s=30, c='green', alpha=0.6, marker='^',
                                    label='真实检测' if t == 0 else None)

                    if false_detections:
                        false_detections = np.array(false_detections)
                        plt.scatter(false_detections[:, 0], false_detections[:, 1],
                                    s=20, c='red', alpha=0.4, marker='x',
                                    label='虚假检测' if t == 0 else None)

        plt.title(f'密集交叉场景 {scenario_idx} (起点:圆形, 终点:方形)')
        plt.xlabel('X 位置')
        plt.ylabel('Y 位置')
        plt.grid(True, alpha=0.3)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')

        if save_path:
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.tight_layout()
            plt.show()


def main():
    """主函数"""
    output_dir = 'dense_crossing_datasets'
    os.makedirs(output_dir, exist_ok=True)

    generator = DenseCrossingMultiTargetTrackingDataGenerator(
        num_scenarios=200,
        num_targets_per_scenario=5,
        scenario_length=100,
        state_dim=4,
        measurement_dim=2,
        area_size=(1000, 1000),
        max_speed=8,
        position_noise_std=2.0,
        measurement_noise_std=5.0,
        false_detection_rate=0.15,
        detection_probability=0.9,
        history_len=4,
        max_measurements=20,
        seed=42
    )

    print("开始生成密集交叉数据集...")
    data = generator.generate_dataset()

    print("分割数据集...")
    train_data, val_data, test_data = generator.split_dataset(
        data, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2
    )

    train_file = os.path.join(output_dir, 'dense_crossing_train.npz')
    val_file = os.path.join(output_dir, 'dense_crossing_val.npz')
    test_file = os.path.join(output_dir, 'dense_crossing_test.npz')

    generator.save_dataset(train_data, train_file)
    generator.save_dataset(val_data, val_file)
    generator.save_dataset(test_data, test_file)

    print("\n验证保存的数据集:")
    generator.verify_dataset(train_file)
    generator.verify_dataset(val_file)
    generator.verify_dataset(test_file)

    print("生成可视化示例...")
    vis_dir = os.path.join(output_dir, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)

    for i in range(min(5, len(train_data['true_trajectories']))):
        generator.visualize_scenario(i, train_data, show_associations=True,
                                     save_path=os.path.join(vis_dir, f'dense_crossing_scenario_{i}.png'))

    print("\n密集交叉数据集生成完成!")
    print(f"训练场景数: {len(train_data['true_trajectories'])}")
    print(f"验证场景数: {len(val_data['true_trajectories'])}")
    print(f"测试场景数: {len(test_data['true_trajectories'])}")
    print(f"场景类型包括: 普通(10%), 简单漏检(10%), 密集交叉(50%), 汇聚(30%)")


if __name__ == "__main__":
    main()