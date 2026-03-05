# ospa_metrics.py
import numpy as np
from scipy.optimize import linear_sum_assignment
import os
import pandas as pd
import matplotlib.pyplot as plt
from pylab import mpl
mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 指定默认字体：解决plot不能显示中文问题
mpl.rcParams['axes.unicode_minus'] = False  # 解决保存图像是负号'-'显示为方块的问题

def ospa_distance(X, Y, c=100.0, p=1):
    """
    计算两组点之间的OSPA距离。

    参数:
    X -- 第一组点（真实值）[m x d]
    Y -- 第二组点（估计值）[n x d]
    c -- 截断参数（默认: 100.0）
    p -- 阶数参数（默认: 1）

    返回:
    ospa -- OSPA距离
    loc_error -- 定位误差组成部分
    card_error -- 基数误差组成部分
    """
    # 提取维度
    m = len(X)
    n = len(Y)

    # 处理空集情况
    if m == 0 and n == 0:
        return 0.0, 0.0, 0.0
    if m == 0:
        return c, 0.0, c
    if n == 0:
        return c, 0.0, c

    # 计算成本矩阵
    cost_matrix = np.zeros((m, n))
    for i in range(m):
        for j in range(n):
            # 仅使用位置分量的欧几里得距离
            dist = np.sqrt(np.sum((X[i][:2] - Y[j][:2]) ** 2))
            # 应用截断
            cost_matrix[i, j] = min(dist, c) ** p

    # 求解分配问题
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    # 计算OSPA距离
    if m <= n:
        # 估计目标多于真实目标
        d_p = np.sum(cost_matrix[row_ind, col_ind]) + (n - m) * (c ** p)
        loc_component = np.sum(cost_matrix[row_ind, col_ind])
        card_component = (n - m) * (c ** p)
    else:
        # 真实目标多于估计目标
        d_p = np.sum(cost_matrix[row_ind, col_ind]) + (m - n) * (c ** p)
        loc_component = np.sum(cost_matrix[row_ind, col_ind])
        card_component = (m - n) * (c ** p)

    # 用m和n的最大值归一化
    ospa = (d_p / max(m, n)) ** (1.0 / p)

    # 计算定位和基数误差组成部分
    if max(m, n) > 0:
        loc_error = ((loc_component / max(m, n)) ** (1.0 / p)) if loc_component > 0 else 0
        card_error = ((card_component / max(m, n)) ** (1.0 / p)) if card_component > 0 else 0
    else:
        loc_error = 0
        card_error = 0

    return ospa, loc_error, card_error


def ospa_over_time(tracking_results, true_trajectories, history_len, c=100.0, p=1):
    """
    计算每个时间步的OSPA距离。

    参数:
    tracking_results -- 跟踪结果字典列表
    true_trajectories -- 真实轨迹列表
    history_len -- 历史长度
    c -- 截断参数（默认: 100.0）
    p -- 阶数参数（默认: 1）

    返回:
    ospa_values -- 每个时间步的OSPA距离列表
    loc_errors -- 每个时间步的定位误差列表
    card_errors -- 每个时间步的基数误差列表
    """
    ospa_values = []
    loc_errors = []
    card_errors = []

    for t, result in enumerate(tracking_results):
        # 获取真实轨迹中的实际时间
        timestamp = result['timestamp']
        actual_t = timestamp - history_len

        # 收集此时间步骤的真实状态
        X = []
        for traj in true_trajectories:
            if actual_t < len(traj):
                X.append(traj[actual_t])

        # 获取估计状态
        Y = result['states']

        # 计算OSPA距离
        ospa, loc_error, card_error = ospa_distance(np.array(X), Y, c, p)

        ospa_values.append(ospa)
        loc_errors.append(loc_error)
        card_errors.append(card_error)

    return ospa_values, loc_errors, card_errors


def plot_average_ospa_over_time(all_results, output_path):
    """
    绘制所有场景每个时间步的平均OSPA距离图表。

    参数:
    all_results -- 每个场景的详细结果列表
    output_path -- 保存图表的路径
    """
    plt.figure(figsize=(12, 8))

    # 找出最长的时间序列长度
    max_length = max([len(r['ospa_values']) for r in all_results])

    # 初始化数据数组
    all_ospa = np.zeros((len(all_results), max_length)) * np.nan

    # 填充数据
    for i, result in enumerate(all_results):
        length = len(result['ospa_values'])
        all_ospa[i, :length] = result['ospa_values']

    # 计算每个时间步的平均值（忽略NaN）
    avg_ospa = np.nanmean(all_ospa, axis=0)

    # 绘制主曲线
    time_steps = range(len(avg_ospa))
    plt.plot(time_steps, avg_ospa, 'b-', linewidth=2, label='平均OSPA距离')

    # 设置图表属性
    plt.title('平均OSPA距离', fontsize=16)
    plt.xlabel('时间(帧)', fontsize=14)
    plt.ylabel('OSPA距离(m)', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=12)

    # 添加统计信息
    avg_overall = np.nanmean(avg_ospa)
    info_text = (
        f"总体平均OSPA: {avg_overall:.4f}\n"
        f"场景数量: {len(all_results)}"
    )
    plt.figtext(0.02, 0.02, info_text, fontsize=12)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"平均OSPA时间图表已保存到: {output_path}")

    return avg_ospa
def evaluate_ospa_on_dataset(matcher, test_data_path, output_dir,
                             history_len=4, state_dim=4, max_measurements=20, max_tracks=5,
                             device='cuda', num_scenarios=40, c=100.0, p=1):
    """
    在测试数据集上评估OSPA指标。

    参数:
    matcher -- 预训练的匹配器对象
    test_data_path -- 测试数据路径
    output_dir -- 结果输出目录
    history_len -- 历史长度
    state_dim -- 状态维度
    max_measurements -- 最大测量数量
    max_tracks -- 最大轨迹数量
    device -- 使用的设备（'cuda'或'cpu'）
    num_scenarios -- 要评估的场景数量
    c -- OSPA的截断参数
    p -- OSPA的阶数参数

    返回:
    results -- 包含评估结果的字典
    """
    # 导入必要的模块
    from Tracker import KalmanTracker
    from utils import track_scenario

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 初始化带有调整参数的跟踪器
    tracker = KalmanTracker(
        matcher=matcher,
        history_len=history_len,
        score_threshold=0.2,  # 降低关联阈值
        max_miss_count=10  # 增加最大丢失计数
    )

    print(f"使用参数: score_threshold=0.2, max_miss_count=10, OSPA parameters c={c}, p={p}")

    # 加载测试数据
    data = np.load(test_data_path, allow_pickle=True)
    true_trajectories = data['true_trajectories']
    measurements = data['measurements']

    # 限制为请求的场景数量
    num_scenarios = min(num_scenarios, len(true_trajectories))

    # 结果存储
    all_results = []
    scenario_metrics = []

    # 创建图表目录
    figures_dir = os.path.join(output_dir, 'ospa_figures')
    os.makedirs(figures_dir, exist_ok=True)

    # 跟踪并评估每个场景
    print(f"\n在{num_scenarios}个场景上评估OSPA指标")

    for scenario_idx in range(num_scenarios):
        print(f"\n处理场景 {scenario_idx + 1}/{num_scenarios}")

        # 获取场景数据
        scenario_tracks = true_trajectories[scenario_idx]
        scenario_measurements = measurements[scenario_idx]

        # 跟踪场景
        tracking_results = track_scenario(
            tracker, scenario_tracks, scenario_measurements, history_len
        )

        # 计算OSPA指标
        ospa_values, loc_errors, card_errors = ospa_over_time(
            tracking_results, scenario_tracks, history_len, c, p
        )

        # 计算时间平均指标
        avg_ospa = np.mean(ospa_values)
        avg_loc_error = np.mean(loc_errors)
        avg_card_error = np.mean(card_errors)

        # 存储场景指标
        scenario_metrics.append({
            'scenario_id': scenario_idx,
            'avg_ospa': avg_ospa,
            'avg_loc_error': avg_loc_error,
            'avg_card_error': avg_card_error,
            'time_steps': len(ospa_values)
        })

        # 存储此场景的所有结果
        all_results.append({
            'scenario_id': scenario_idx,
            'ospa_values': ospa_values,
            'loc_errors': loc_errors,
            'card_errors': card_errors
        })

        # 绘制此场景的OSPA指标
        plot_ospa_metrics(
            ospa_values, loc_errors, card_errors,
            os.path.join(figures_dir, f'scenario_{scenario_idx}_ospa.png'),
            scenario_idx
        )

        print(
            f"场景 {scenario_idx} - 平均 OSPA: {avg_ospa:.4f}, 定位误差: {avg_loc_error:.4f}, 基数误差: {avg_card_error:.4f}")

    # 计算总体指标
    avg_metrics = {
        'overall_avg_ospa': np.mean([m['avg_ospa'] for m in scenario_metrics]),
        'overall_avg_loc_error': np.mean([m['avg_loc_error'] for m in scenario_metrics]),
        'overall_avg_card_error': np.mean([m['avg_card_error'] for m in scenario_metrics]),
    }

    # 打印总体结果
    print("\n总体 OSPA 指标:")
    print(f"平均 OSPA: {avg_metrics['overall_avg_ospa']:.4f}")
    print(f"平均定位误差: {avg_metrics['overall_avg_loc_error']:.4f}")
    print(f"平均基数误差: {avg_metrics['overall_avg_card_error']:.4f}")

    # 将指标保存为CSV
    create_metrics_csv(scenario_metrics, avg_metrics, os.path.join(output_dir, 'ospa_metrics.csv'))

    # 创建摘要图表
    create_summary_plots(scenario_metrics, all_results, os.path.join(output_dir, 'ospa_summary.png'))

    avg_ospa= plot_average_ospa_over_time(
        all_results,
        os.path.join(output_dir, 'average_ospa_over_time.png')
    )
    return {
        'scenario_metrics': scenario_metrics,
        'avg_metrics': avg_metrics,
        'all_results': all_results
    }


def plot_ospa_metrics(ospa_values, loc_errors, card_errors, output_path, scenario_id):
    """
    绘制场景的OSPA指标随时间变化图。

    参数:
    ospa_values -- OSPA距离列表
    loc_errors -- 定位误差列表
    card_errors -- 基数误差列表
    output_path -- 保存图表的路径
    scenario_id -- 场景ID（用于标题）
    """
    plt.figure(figsize=(12, 8))

    time_steps = range(len(ospa_values))

    plt.subplot(3, 1, 1)
    plt.plot(time_steps, ospa_values, 'b-', linewidth=2)
    plt.title(f'场景 {scenario_id}: OSPA距离随时间变化', fontsize=14)
    plt.ylabel('OSPA距离', fontsize=12)
    plt.grid(True, alpha=0.3)

    plt.subplot(3, 1, 2)
    plt.plot(time_steps, loc_errors, 'g-', linewidth=2)
    plt.title('定位误差分量', fontsize=14)
    plt.ylabel('误差', fontsize=12)
    plt.grid(True, alpha=0.3)

    plt.subplot(3, 1, 3)
    plt.plot(time_steps, card_errors, 'r-', linewidth=2)
    plt.title('基数误差分量', fontsize=14)
    plt.xlabel('时间步', fontsize=12)
    plt.ylabel('误差', fontsize=12)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()



def create_metrics_csv(scenario_metrics, avg_metrics, output_path):
    """
    创建包含场景指标的CSV文件。

    参数:
    scenario_metrics -- 场景指标字典列表
    avg_metrics -- 平均指标字典
    output_path -- 保存CSV文件的路径
    """
    # 为场景指标创建DataFrame
    df = pd.DataFrame(scenario_metrics)

    # 添加平均指标行
    avg_row = {
        'scenario_id': '平均',
        'avg_ospa': avg_metrics['overall_avg_ospa'],
        'avg_loc_error': avg_metrics['overall_avg_loc_error'],
        'avg_card_error': avg_metrics['overall_avg_card_error'],
        'time_steps': df['time_steps'].mean()
    }

    # 附加平均行
    df = pd.concat([df, pd.DataFrame([avg_row])], ignore_index=True)

    # 保存为CSV
    df.to_csv(output_path, index=False)
    print(f"指标已保存到 {output_path}")


def create_summary_plots(scenario_metrics, all_results, output_path):
    """
    为所有场景创建摘要图表。

    参数:
    scenario_metrics -- 场景指标字典列表
    all_results -- 每个场景的详细结果列表
    output_path -- 保存图表的路径
    """
    plt.figure(figsize=(15, 12))

    # 图1: 每个场景的平均OSPA、定位和基数误差
    plt.subplot(2, 2, 1)
    scenarios = [m['scenario_id'] for m in scenario_metrics]
    ospa_vals = [m['avg_ospa'] for m in scenario_metrics]
    loc_vals = [m['avg_loc_error'] for m in scenario_metrics]
    card_vals = [m['avg_card_error'] for m in scenario_metrics]

    width = 0.25
    x = np.arange(len(scenarios))

    plt.bar(x - width, ospa_vals, width, label='OSPA', color='blue', alpha=0.7)
    plt.bar(x, loc_vals, width, label='定位误差', color='green', alpha=0.7)
    plt.bar(x + width, card_vals, width, label='基数误差', color='red', alpha=0.7)

    plt.xlabel('场景ID', fontsize=12)
    plt.ylabel('误差', fontsize=12)
    plt.title('各场景平均误差', fontsize=14)
    plt.xticks(x, scenarios)
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 图2: 所有场景OSPA值的箱线图
    plt.subplot(2, 2, 2)
    ospa_data = [r['ospa_values'] for r in all_results]
    plt.boxplot(ospa_data, labels=scenarios)
    plt.xlabel('场景ID', fontsize=12)
    plt.ylabel('OSPA距离', fontsize=12)
    plt.title('各场景OSPA分布', fontsize=14)
    plt.grid(True, alpha=0.3)

    # 图3: 堆叠条形图显示定位误差与基数误差的比例
    plt.subplot(2, 2, 3)

    loc_proportions = [m['avg_loc_error'] / (m['avg_ospa'] + 1e-10) for m in scenario_metrics]
    card_proportions = [m['avg_card_error'] / (m['avg_ospa'] + 1e-10) for m in scenario_metrics]

    plt.bar(scenarios, loc_proportions, label='定位误差', color='green', alpha=0.7)
    plt.bar(scenarios, card_proportions, bottom=loc_proportions, label='基数误差', color='red', alpha=0.7)

    plt.xlabel('场景ID', fontsize=12)
    plt.ylabel('比例', fontsize=12)
    plt.title('各场景误差组成', fontsize=14)
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 图4: 几个选定场景的OSPA随时间变化的折线图
    plt.subplot(2, 2, 4)

    # 选择最多5个场景显示
    selected_scenarios = min(5, len(all_results))
    for i in range(selected_scenarios):
        plt.plot(all_results[i]['ospa_values'], label=f'场景 {i}')

    plt.xlabel('时间步', fontsize=12)
    plt.ylabel('OSPA距离', fontsize=12)
    plt.title('选定场景的OSPA随时间变化', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()