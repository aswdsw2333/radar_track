import numpy as np
from scipy.optimize import linear_sum_assignment

def linear_assignment_problem(cost_matrix):
    """
    线性分配问题求解(匈牙利算法)

    参数:
    cost_matrix -- 成本矩阵

    返回:
    row_indices, col_indices -- 分配结果
    """
    return linear_sum_assignment(cost_matrix)


def calculate_tracking_metrics(true_trajectories, tracking_results, history_len, distance_threshold=30.0):
    """
    计算跟踪性能指标

    参数:
    true_trajectories -- 真实轨迹列表
    tracking_results -- 跟踪结果列表
    history_len -- 历史轨迹长度
    distance_threshold -- 匹配阈值(距离)

    返回:
    metrics -- 性能指标
    """
    # 初始化指标
    metrics = {
        'tp': 0,  # 真阳性
        'fp': 0,  # 假阳性
        'fn': 0,  # 假阴性
        'id_switches': 0,  # ID切换次数
        'fragmentation': 0,  # 轨迹碎片化
        'distances': [],  # 匹配距离
        'total_gt': 0  # 总真实目标
    }

    # 跟踪每个GT轨迹的ID分配
    gt_id_assignments = {}         # gt_idx -> 最后一次匹配的 track_id
    last_frame_assignments = {}    # ★ 新增：上一帧的分配 gt_idx -> track_id
    track_assignments_prev = {}    # track_id -> gt_idx

    print("\n详细跟踪评估:")

    # 记录所有距离
    all_distances = []

    # 处理每一个时间步
    for t, result in enumerate(tracking_results):
        # 当前时间步的实际时间戳
        timestamp = result['timestamp']
        actual_t = timestamp - history_len  # 调整以匹配真实轨迹索引

        # 获取预测和真实状态
        pred_states = result['states']
        pred_ids = result['ids']

        # 收集当前时间步的真实目标（★ 修复：跳过已出界的目标）
        true_targets = []
        for gt_idx, traj in enumerate(true_trajectories):
            if actual_t >= len(traj):
                continue
            # 出界检测：速度为0的帧表示目标已消失
            state = traj[actual_t]
            if actual_t >= 1 and abs(state[2]) < 1e-6 and abs(state[3]) < 1e-6:
                # 确认是否真的出界（连续几帧速度都是0）
                is_gone = True
                for tt in range(max(0, actual_t-2), min(len(traj), actual_t+1)):
                    if abs(traj[tt, 2]) > 1e-6 or abs(traj[tt, 3]) > 1e-6:
                        is_gone = False
                        break
                if is_gone:
                    continue  # 目标已出界，不计入评估
            true_targets.append((gt_idx, state))

        metrics['total_gt'] += len(true_targets)

        print(f"\n时间步 {timestamp}: 真实目标 {len(true_targets)}, 预测轨迹 {len(pred_states)}")

        # 如果没有预测或没有真实目标，继续下一步
        if len(pred_states) == 0 or len(true_targets) == 0:
            if len(pred_states) > 0:
                metrics['fp'] += len(pred_states)
                print(f"  所有 {len(pred_states)} 个预测为假阳性 (FP)")
            if len(true_targets) > 0:
                metrics['fn'] += len(true_targets)
                print(f"  所有 {len(true_targets)} 个真实目标为假阴性 (FN)")
            continue

        # ★ 关键修复：构造两个距离矩阵
        # 1. 原始距离矩阵（用于匹配后记录 MOTP）
        # 2. 门控距离矩阵（距离超过阈值的设为极大值，匈牙利不会选它）
        distance_matrix = np.zeros((len(true_targets), len(pred_states)))
        gated_matrix    = np.zeros((len(true_targets), len(pred_states)))
        for i, (gt_idx, gt_state) in enumerate(true_targets):
            for j, pred_state in enumerate(pred_states):
                distance = np.sqrt(np.sum((gt_state[:2] - pred_state[:2]) ** 2))
                distance_matrix[i, j] = distance
                # 门内才考虑匹配，门外设为极大代价
                gated_matrix[i, j] = distance if distance <= distance_threshold else 1e9
                all_distances.append(distance)

        print(f"  距离矩阵 (真实目标 x 预测):")
        print(distance_matrix)

        # 使用匈牙利算法在门控矩阵上分配
        row_indices, col_indices = linear_assignment_problem(gated_matrix)

        # 统计匹配对、误检和漏检
        matched_pairs = []
        matched_pred_indices = set()
        matched_gt_indices_set = set()

        for gt_i, pred_i in zip(row_indices, col_indices):
            gt_idx, gt_state = true_targets[gt_i]
            pred_state = pred_states[pred_i]
            pred_id = pred_ids[pred_i]
            distance = distance_matrix[gt_i, pred_i]   # 用原始距离记录 MOTP

            # ★ 只有距离真的小于阈值才算匹配成功
            if distance <= distance_threshold:
                matched_pairs.append((gt_idx, pred_id, distance))
                matched_pred_indices.add(pred_i)
                matched_gt_indices_set.add(gt_i)
                metrics['tp'] += 1
                metrics['distances'].append(distance)
                print(f"  匹配: 真实目标 {gt_idx} -> 轨迹 {pred_id}, 距离 {distance:.2f} (TP)")
            # else：匈牙利在门控矩阵下不会选这种配对，走到这里说明所有配对都被裁掉了
            # 这种情况下 gt_i 和 pred_i 都算"未匹配"，在下面单独统计

        # 处理未匹配的预测和真实目标
        matched_gt_indices = set(gt_idx for gt_idx, _, _ in matched_pairs)

        # ★ 未匹配预测 = 所有预测 - 成功匹配的预测 = FP
        for i in range(len(pred_states)):
            if i not in matched_pred_indices:
                metrics['fp'] += 1
                print(f"  未匹配轨迹: ID {pred_ids[i]} (FP)")

        # ★ 未匹配真实 = 所有真实 - 成功匹配的真实 = FN
        for i, (gt_idx, _) in enumerate(true_targets):
            if i not in matched_gt_indices_set:
                metrics['fn'] += 1
                print(f"  未匹配真实目标: ID {gt_idx} (FN)")

        # 处理ID切换和碎片化
        current_assignments = {}  # gt_idx -> track_id

        for gt_idx, track_id, _ in matched_pairs:
            current_assignments[gt_idx] = track_id

            # ★ 修复：只有当前帧和上一帧都有匹配，且 track_id 不同，才算 IDS
            # 原逻辑把"轨迹碎片"（漏检中断后重续）也计入 IDS，数值虚高
            if gt_idx in last_frame_assignments:
                prev_track_id = last_frame_assignments[gt_idx]
                if track_id != prev_track_id:
                    metrics['id_switches'] += 1
                    print(f"  ID切换: 真实目标 {gt_idx} 从轨迹 {prev_track_id} -> {track_id}")

            gt_id_assignments[gt_idx] = track_id

        # 检测轨迹碎片化 - 轨迹被中断后重新跟踪
        for track_id, gt_idx in track_assignments_prev.items():
            if gt_idx in current_assignments and current_assignments[gt_idx] != track_id:
                # 之前的轨迹分配给了不同的目标，而原目标被分配了新的轨迹ID
                metrics['fragmentation'] += 1
                print(f"  轨迹碎片化: 真实目标 {gt_idx} 原轨迹 {track_id} 现轨迹 {current_assignments[gt_idx]}")

        # 更新上一步的轨迹分配
        track_assignments_prev = {track_id: gt_idx for gt_idx, track_id in current_assignments.items()}
        last_frame_assignments = current_assignments.copy()   # ★ 记录当前帧，供下一帧比较

    # 打印距离分布
    if all_distances:
        all_distances = np.array(all_distances)
        print(
            f"\n距离统计: 最小值={np.min(all_distances):.2f}, 最大值={np.max(all_distances):.2f}, 平均值={np.mean(all_distances):.2f}, 中位数={np.median(all_distances):.2f}")
        print(
            f"距离分布 (分位数): 10%={np.percentile(all_distances, 10):.2f}, 25%={np.percentile(all_distances, 25):.2f}, 50%={np.percentile(all_distances, 50):.2f}, 75%={np.percentile(all_distances, 75):.2f}, 90%={np.percentile(all_distances, 90):.2f}")

        # 推荐阈值
        recommended_threshold = np.percentile(all_distances, 90)
        print(f"推荐距离阈值 (90%分位数): {recommended_threshold:.2f}")

    # 计算最终指标
    total_gt = max(1, metrics['total_gt'])
    total_matches = len(metrics['distances'])

    # 多目标跟踪准确率 (1 - 错误率)
    mota_errors = metrics['fn'] + metrics['fp'] + metrics['id_switches']
    metrics['mota'] = max(0.0, 1.0 - mota_errors / total_gt)

    # 多目标跟踪精度 (平均匹配距离)
    metrics['motp'] = np.mean(metrics['distances']) if metrics['distances'] else float('inf')

    # 计算召回率和精确率
    metrics['recall'] = metrics['tp'] / max(1, metrics['tp'] + metrics['fn'])
    metrics['precision'] = metrics['tp'] / max(1, metrics['tp'] + metrics['fp'])

    # 打印详细指标
    print(f"\n详细指标结果:")
    print(f"总真实目标数: {total_gt}")
    print(f"真阳性 (TP): {metrics['tp']}")
    print(f"假阳性 (FP): {metrics['fp']}")
    print(f"假阴性 (FN): {metrics['fn']}")
    print(f"ID切换: {metrics['id_switches']}")
    print(f"轨迹碎片化: {metrics['fragmentation']}")
    print(f"MOTA = 1 - (FN + FP + ID切换) / 总目标数 = {metrics['mota']:.4f}")
    print(f"MOTP = 平均匹配距离 = {metrics['motp']:.4f}")
    print(f"召回率 = TP / (TP + FN) = {metrics['recall']:.4f}")
    print(f"精确率 = TP / (TP + FP) = {metrics['precision']:.4f}")

    return metrics


def track_scenario(tracker, true_trajectories, measurements, history_len):
    """
    对单个场景进行跟踪

    参数:
    tracker -- 跟踪器
    true_trajectories -- 真实轨迹列表
    measurements -- 测量列表
    history_len -- 历史轨迹长度

    返回:
    tracking_results -- 跟踪结果
    """
    # 使用初始轨迹初始化跟踪器
    initial_tracks = [track[:history_len] for track in true_trajectories]
    tracker.initialize_with_tracks(initial_tracks)

    # 跟踪结果
    tracking_results = []

    # 对每个时间步进行跟踪
    for t in range(history_len, len(measurements)):
        # 当前测量
        current_meas = measurements[t]

        # 如果是空测量，创建空数组
        if len(current_meas) == 0:
            current_meas = np.zeros((0, true_trajectories[0].shape[1]))

        print(f"\n时间步 {t}: 有 {len(current_meas)} 个测量点")

        # 获取真实轨迹在当前时间步的状态
        current_true_states = []
        for i, traj in enumerate(true_trajectories):
            if t < len(traj):
                current_true_states.append((i, traj[t]))

        print(f"真实目标数: {len(current_true_states)}")

        # 更新前的轨迹状态
        before_states, before_ids = tracker.get_tracks_states()
        print(f"更新前轨迹数: {len(before_states)}")

        # 更新跟踪器
        predicted_states = tracker.update(current_meas, timestamp=t)

        # 获取跟踪状态
        track_states, track_ids = tracker.get_tracks_states()
        print(f"更新后轨迹数: {len(track_states)}")

        # 计算与真实状态的差异
        if len(track_states) > 0 and len(current_true_states) > 0:
            # 为每个跟踪状态找到最近的真实状态
            for i, (state, track_id) in enumerate(zip(track_states, track_ids)):
                min_dist = float('inf')
                closest_gt = -1
                for gt_idx, gt_state in current_true_states:
                    # 计算位置距离
                    dist = np.sqrt(np.sum((state[:2] - gt_state[:2]) ** 2))
                    if dist < min_dist:
                        min_dist = dist
                        closest_gt = gt_idx

                if closest_gt >= 0:
                    gt_state = current_true_states[closest_gt][1]
                    print(
                        f"轨迹 {track_id} 位置: {state[:2]}, 最近真实目标 {closest_gt} 位置: {gt_state[:2]}, 距离: {min_dist:.2f}")
                    if len(state) >= 4 and len(gt_state) >= 4:
                        vel_diff = np.sqrt(np.sum((state[2:4] - gt_state[2:4]) ** 2))
                        print(f"速度差异: {vel_diff:.2f}, 轨迹速度: {state[2:4]}, 真实速度: {gt_state[2:4]}")

        # 保存跟踪结果
        tracking_results.append({
            'timestamp': t,
            'states': track_states.copy() if len(track_states) > 0 else np.array([]),
            'ids': track_ids.copy(),
            'measurements': current_meas.copy()
        })

    return tracking_results