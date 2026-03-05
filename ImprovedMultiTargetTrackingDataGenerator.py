import numpy as np
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
from pylab import mpl

mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei']
mpl.rcParams['axes.unicode_minus'] = False


class FixedMultiTargetTrackingDataGenerator:
    """修复的多目标跟踪数据生成器，解决数据保存的形状问题"""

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

        self.scenario_types = {
            'normal': 0.7,
            'simple_missing': 0.3,
        }

    def generate_trajectory(self):
        """生成单个轨迹"""
        padding = self.max_speed * self.scenario_length * 0.2

        initial_position = np.random.uniform(
            [padding, padding],
            [self.area_size[0] - padding, self.area_size[1] - padding]
        )

        initial_velocity = np.random.uniform(
            [-self.max_speed, -self.max_speed],
            [self.max_speed, self.max_speed]
        )

        initial_state = np.concatenate([initial_position, initial_velocity])

        dt = 1.0
        A = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])

        true_trajectory = np.zeros((self.scenario_length, self.state_dim))
        noisy_trajectory = np.zeros((self.scenario_length, self.state_dim))

        true_trajectory[0] = initial_state
        noisy_trajectory[0] = initial_state

        for t in range(1, self.scenario_length):
            true_trajectory[t] = A @ true_trajectory[t - 1]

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
            num_false = int(np.round(num_targets * self.false_detection_rate))
            for _ in range(num_false):
                false_pos = np.random.uniform(
                    [0, 0],
                    [self.area_size[0], self.area_size[1]],
                    self.measurement_dim
                )
                time_measurements.append(false_pos)
                time_labels.append(0)

            # 转换为numpy数组并限制数量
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

            # 确保测量为4维，添加速度分量（设为0）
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
            # 创建固定大小的关联矩阵
            assoc_matrix = np.zeros((num_targets, self.max_measurements))

            current_measurements = measurements[t]
            num_measurements = len(current_measurements)

            if num_measurements == 0:
                association_matrices.append(assoc_matrix)
                continue

            # 计算距离矩阵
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

                for _ in range(num_targets):
                    true_traj, noisy_traj = self.generate_trajectory()
                    true_trajectories_scenario.append(true_traj)
                    noisy_trajectories_scenario.append(noisy_traj)

                if scenario_type == 'normal':
                    detection_pattern = np.random.random(
                        (self.scenario_length, num_targets)) < self.detection_probability
                    measurements, labels, _ = self.generate_measurements_with_pattern(
                        true_trajectories_scenario, detection_pattern
                    )
                elif scenario_type == 'simple_missing':
                    detection_pattern = self.generate_simple_missing_pattern(
                        num_targets, self.scenario_length
                    )
                    measurements, labels, _ = self.generate_measurements_with_pattern(
                        true_trajectories_scenario, detection_pattern
                    )

                true_trajectories_all.append(true_trajectories_scenario)
                noisy_trajectories_all.append(noisy_trajectories_scenario)
                measurements_all.append(measurements)
                labels_all.append(labels)
                detection_patterns_all.append(detection_pattern)

        # 生成关联矩阵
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

        # 创建一个包含所有数据的字典，但使用object数组来处理不规则结构
        save_data = {}

        for key, value in data.items():
            if key in ['measurements', 'labels']:
                # 对于不规则的measurements和labels，保存为object数组
                print(f"处理 {key} (不规则数据)...")
                save_data[key] = np.array(value, dtype=object)
            elif key == 'association_matrices':
                # 关联矩阵应该是规则的，但也保存为object数组以防万一
                print(f"处理 {key}...")
                save_data[key] = np.array(value, dtype=object)
            else:
                # 其他数据（如true_trajectories）保存为常规数组
                print(f"处理 {key}...")
                try:
                    save_data[key] = np.array(value)
                except ValueError:
                    # 如果常规数组失败，则使用object数组
                    save_data[key] = np.array(value, dtype=object)

        # 保存数据
        try:
            np.savez_compressed(filename, **save_data)
            print(f"✅ 数据集已成功保存至 {filename}")
        except Exception as e:
            print(f"❌ 保存失败: {e}")
            # 尝试使用pickle保存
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

        for i, traj in enumerate(true_trajectories):
            plt.plot(traj[:, 0], traj[:, 1], '-', linewidth=2,
                     label=f'真实轨迹 {i + 1}' if i == 0 else None)

        for i, traj in enumerate(noisy_trajectories):
            plt.plot(traj[:, 0], traj[:, 1], '--', linewidth=1,
                     label=f'带噪声轨迹 {i + 1}' if i == 0 else None)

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
                                    s=30, c='green', alpha=0.5,
                                    label='真实检测' if t == 0 else None)

                    if false_detections:
                        false_detections = np.array(false_detections)
                        plt.scatter(false_detections[:, 0], false_detections[:, 1],
                                    s=20, c='red', alpha=0.3,
                                    label='虚假检测' if t == 0 else None)

        plt.title(f'场景 {scenario_idx}')
        plt.xlabel('X 位置')
        plt.ylabel('Y 位置')
        plt.grid(True)
        plt.legend()

        if save_path:
            plt.savefig(save_path)
            plt.close()
        else:
            plt.show()


def main():
    """主函数"""
    output_dir = 'datasets'
    os.makedirs(output_dir, exist_ok=True)

    generator = FixedMultiTargetTrackingDataGenerator(
        num_scenarios=200,
        num_targets_per_scenario=5,
        scenario_length=100,
        state_dim=4,
        measurement_dim=2,
        area_size=(1000, 1000),
        max_speed=10,
        position_noise_std=2.0,
        measurement_noise_std=5.0,
        false_detection_rate=0.1,
        detection_probability=0.95,
        history_len=4,
        max_measurements=20,
        seed=42
    )

    # 生成数据集
    print("开始生成数据集...")
    data = generator.generate_dataset()

    # 分割数据集
    print("分割数据集...")
    train_data, val_data, test_data = generator.split_dataset(
        data, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2
    )

    # 保存数据集
    train_file = os.path.join(output_dir, 'dataset_train.npz')
    val_file = os.path.join(output_dir, 'dataset_val.npz')
    test_file = os.path.join(output_dir, 'dataset_test.npz')

    generator.save_dataset(train_data, train_file)
    generator.save_dataset(val_data, val_file)
    generator.save_dataset(test_data, test_file)

    # 验证数据集
    print("\n验证保存的数据集:")
    generator.verify_dataset(train_file)
    generator.verify_dataset(val_file)
    generator.verify_dataset(test_file)

    # 可视化示例
    print("生成可视化示例...")
    vis_dir = os.path.join(output_dir, 'visualizations')
    os.makedirs(vis_dir, exist_ok=True)

    generator.visualize_scenario(0, train_data, show_associations=True,
                                 save_path=os.path.join(vis_dir, 'train_scenario_0.png'))

    print("\n数据集生成完成!")
    print(f"训练场景数: {len(train_data['true_trajectories'])}")
    print(f"验证场景数: {len(val_data['true_trajectories'])}")
    print(f"测试场景数: {len(test_data['true_trajectories'])}")


if __name__ == "__main__":
    main()