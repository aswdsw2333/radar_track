"""
compare_algorithms.py
=====================
KAST-Net 与经典跟踪算法的 OSPA 对比实验
对比算法：
  1. KAST-Net     （本文方法）
  2. 匈牙利算法    （纯欧氏距离 + 匈牙利分配）
  3. 最近邻 (NN)   （马氏距离门 + 匈牙利）
  4. PDA           （概率数据关联）
  5. JPDA          （联合概率数据关联）

统一评估指标：
  - 逐帧 OSPA 距离（前 50 帧均值曲线）
  - 平均 OSPA / Loc Error / Card Error
  - MOTA / MOTP / Precision / Recall

输出：
  results/algorithm_comparison/
    comparison_ospa_curves.png   — OSPA 曲线对比
    comparison_bar.png           — 各指标柱状图对比
    comparison_table.csv         — 数值表（可直接贴论文）

运行：
  cd "E:\\tracker_radar _improved_6.10"
  python compare_algorithms.py
"""
import os, sys, io, csv, contextlib
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm
from pylab import mpl

mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei']
mpl.rcParams['axes.unicode_minus'] = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from TransformerDA import TransformerMatcherWithTraining
from Tracker import KalmanFilter, KalmanTracker, Track
from ospa_distance import ospa_distance
from tracking_algoritms_comparison import (
    NearestNeighborTracker, PDATracker, JPDATracker,
    track_scenario_with_algorithm
)
from utils import track_scenario

# ══════════════════════════════════════════════════════
# 配置
# ══════════════════════════════════════════════════════
CFG = {
    'model_path':       'models/best_model.pt',
    'test_data':        'dense_crossing_datasets/dense_crossing_test.npz',
    'output_dir':       'results/algorithm_comparison',
    'device':           'cuda' if torch.cuda.is_available() else 'cpu',
    'history_len':      4,
    'state_dim':        4,
    'max_measurements': 20,
    'max_tracks':       5,
    'd_model':          64,
    'num_layers':       2,
    'num_scenarios':    10,   # 参与对比的场景数
    'eval_frames':      50,   # 每场景取前 N 帧
    'ospa_c':           100.0,
    'ospa_p':           1,
    'kast_thresh':      0.3,  # KAST-Net 匹配概率阈值
    'dist_gate_nn':     30.0, # NN 距离门（米）
    'dist_gate_hung':   50.0, # 纯匈牙利距离门（米）
    'match_dist':       50.0, # MOTA 计算的匹配阈值
}
os.makedirs(CFG['output_dir'], exist_ok=True)

# 绘图颜色 / 线型（每个算法固定一种，方便论文区分）
ALGO_STYLE = {
    'KAST-Net': {'color': '#C0201D', 'ls': '-',  'lw': 2.5, 'marker': 'o'},
    '匈牙利算法': {'color': '#2166AC', 'ls': '--', 'lw': 1.8, 'marker': 's'},
    'NN':        {'color': '#1A9850', 'ls': '-.',  'lw': 1.8, 'marker': '^'},
    'PDA':       {'color': '#F46D43', 'ls': ':',  'lw': 1.8, 'marker': 'D'},
    'JPDA':      {'color': '#762A83', 'ls': '--', 'lw': 1.8, 'marker': 'v'},
}


# ══════════════════════════════════════════════════════
# 工具：屏蔽内部 print
# ══════════════════════════════════════════════════════
@contextlib.contextmanager
def silent():
    old = sys.stdout
    sys.stdout = io.StringIO()
    try:
        yield
    finally:
        sys.stdout = old


# ══════════════════════════════════════════════════════
# 纯匈牙利距离跟踪器（基线，不需要神经网络）
# ══════════════════════════════════════════════════════
class HungarianTracker:
    """纯欧氏距离 + 匈牙利分配，作为最简单的基线"""

    def __init__(self, history_len=4, dist_gate=50.0, max_miss=5, confirm_hits=3):
        self.kf        = KalmanFilter()
        self.tracks    = []
        self.next_id   = 0
        self.hl        = history_len
        self.gate      = dist_gate
        self.max_miss  = max_miss
        self.confirm   = confirm_hits

    def reset(self):
        self.tracks = []; self.next_id = 0

    def initialize_with_tracks(self, initial_tracks):
        self.reset()
        for hist in initial_tracks:
            if len(hist) == 0:
                continue
            t = Track(hist[-1].astype(np.float32), self.next_id, self.max_miss)
            t.history = [s.astype(np.float32) for s in hist]
            t.age     = len(hist)
            t.hits    = self.confirm          # 初始轨迹直接确认
            t.state_type = 'Confirmed'
            self.tracks.append(t); self.next_id += 1

    def predict(self):
        return [t.predict(self.kf) for t in self.tracks]

    def update(self, measurements, timestamp=None):
        self.predict()
        if len(measurements) == 0:
            for t in self.tracks: t.mark_missed()
            self._prune(); return []
        if len(self.tracks) == 0:
            for m in measurements: self._new_track(m)
            return []

        # 欧氏距离代价矩阵
        D = np.array([[np.linalg.norm(t.state[:2] - m[:2])
                       for m in measurements]
                      for t in self.tracks])
        ri, ci = linear_sum_assignment(D)

        hit_t, hit_m = set(), set()
        for r, c in zip(ri, ci):
            if D[r, c] <= self.gate:
                self.tracks[r].update(self.kf, measurements[c])
                hit_t.add(r); hit_m.add(c)

        for i, t in enumerate(self.tracks):
            if i not in hit_t: t.mark_missed()
        for j, m in enumerate(measurements):
            if j not in hit_m: self._new_track(m)

        self._prune(); return []

    def _new_track(self, m):
        s = np.zeros(4, dtype=np.float32)
        s[:min(len(m), 4)] = m[:4]
        t = Track(s, self.next_id, self.max_miss)
        self.tracks.append(t); self.next_id += 1

    def _prune(self):
        self.tracks = [t for t in self.tracks
                       if (t.state_type == 'Confirmed' and t.missed_count < self.max_miss)
                       or (t.state_type == 'Tentative' and t.missed_count < 2)]

    def get_tracks_states(self):
        s = [(t.state.copy(), t.track_id)
             for t in self.tracks if t.state_type == 'Confirmed']
        if not s: return np.array([]), []
        states, ids = zip(*s)
        return np.array(states), list(ids)


# ══════════════════════════════════════════════════════
# 核心：对单个场景跑某个 tracker，返回逐帧 OSPA
# ══════════════════════════════════════════════════════
def run_one_scenario(tracker, traj, meas, cfg, use_kast=False):
    """
    统一入口：
      use_kast=True  → 调用 utils.track_scenario（支持KAST-Net的级联匹配）
      use_kast=False → 调用本文件内的通用跟踪循环
    返回：(ospa_list, loc_list, card_list) 各长度 eval_frames
    """
    hl = cfg['history_len']
    nf = cfg['eval_frames']
    c, p = cfg['ospa_c'], cfg['ospa_p']

    with silent():
        if use_kast:
            results = track_scenario(tracker, traj, meas, hl)
        else:
            results = _generic_track(tracker, traj, meas, hl)

    results = results[:nf]
    ospa_v, loc_v, card_v = [], [], []

    for res in results:
        ts  = res['timestamp']
        t_actual = ts - hl
        X = [traj[i][t_actual] for i in range(len(traj))
             if t_actual < len(traj[i])]
        Y = res['states']

        if len(X) == 0 and (not hasattr(Y, '__len__') or len(Y) == 0):
            ospa_v.append(0.0); loc_v.append(0.0); card_v.append(0.0)
        else:
            X_arr = np.array(X) if X else np.zeros((0, 4))
            Y_arr = np.array(Y) if hasattr(Y, '__len__') and len(Y) > 0 else np.zeros((0, 4))
            o, l, cd = ospa_distance(X_arr, Y_arr, c, p)
            ospa_v.append(o); loc_v.append(l); card_v.append(cd)

    # 帧数不足时补最坏值
    while len(ospa_v) < nf:
        ospa_v.append(c); loc_v.append(c); card_v.append(0.0)

    return ospa_v[:nf], loc_v[:nf], card_v[:nf]


def _generic_track(tracker, traj, meas, history_len):
    """通用跟踪循环（复用 track_scenario 的逻辑，不依赖特定 tracker 接口）"""
    initial = [t[:history_len] for t in traj]
    tracker.initialize_with_tracks(initial)
    results = []
    for t in range(history_len, len(meas)):
        cm = np.array(meas[t]) if len(meas[t]) > 0 else np.zeros((0, traj[0].shape[1]))
        tracker.update(cm, timestamp=t)
        states, ids = tracker.get_tracks_states()
        results.append({
            'timestamp': t,
            'states':    states.copy() if len(states) > 0 else np.array([]),
            'ids':       list(ids),
        })
    return results


# ══════════════════════════════════════════════════════
# MOTA / MOTP / Precision / Recall（逐帧汇总版）
# ══════════════════════════════════════════════════════
def compute_mota_motp(tracker, traj, meas, cfg, use_kast=False):
    hl  = cfg['history_len']
    thr = cfg['match_dist']

    with silent():
        if use_kast:
            results = track_scenario(tracker, traj, meas, hl)
        else:
            results = _generic_track(tracker, traj, meas, hl)
    results = results[:cfg['eval_frames']]

    tp_total = fp_total = fn_total = ids_total = 0
    dist_list = []
    gt_id_map = {}   # gt_idx -> last assigned track_id

    for res in results:
        ts = res['timestamp']
        t_actual = ts - hl
        gt_list = [(i, traj[i][t_actual]) for i in range(len(traj))
                   if t_actual < len(traj[i])]
        pr_states = res['states']
        pr_ids    = res['ids']

        if len(gt_list) == 0 and len(pr_states) == 0:
            continue
        if len(gt_list) == 0:
            fp_total += len(pr_states); continue
        if len(pr_states) == 0:
            fn_total += len(gt_list); continue

        D = np.array([[np.linalg.norm(g[:2] - p[:2])
                       for p in pr_states]
                      for _, g in gt_list])
        ri, ci = linear_sum_assignment(D)

        hit_gt, hit_pr = set(), set()
        for r, c in zip(ri, ci):
            if D[r, c] <= thr:
                gt_idx = gt_list[r][0]
                pr_id  = pr_ids[c]
                dist_list.append(D[r, c])
                tp_total += 1
                hit_gt.add(r); hit_pr.add(c)
                if gt_idx in gt_id_map and gt_id_map[gt_idx] != pr_id:
                    ids_total += 1
                gt_id_map[gt_idx] = pr_id

        fp_total += len(pr_states) - len(hit_pr)
        fn_total += len(gt_list)   - len(hit_gt)

    total_gt = max(1, tp_total + fn_total)
    mota = max(0.0, 1.0 - (fn_total + fp_total + ids_total) / total_gt)
    motp = float(np.mean(dist_list)) if dist_list else float('inf')
    prec = tp_total / max(1, tp_total + fp_total)
    rec  = tp_total / max(1, tp_total + fn_total)
    return {'mota': mota, 'motp': motp, 'precision': prec, 'recall': rec}


# ══════════════════════════════════════════════════════
# 初始化所有算法跟踪器
# ══════════════════════════════════════════════════════
def build_trackers(cfg):
    print("  加载模型与初始化跟踪器...")

    # KAST-Net
    matcher = TransformerMatcherWithTraining(
        state_dim=cfg['state_dim'], history_len=cfg['history_len'],
        d_model=cfg['d_model'], num_layers=cfg['num_layers'],
        max_measurements=cfg['max_measurements'],
        max_tracks=cfg['max_tracks'], device=cfg['device'],
    )
    matcher.load_model(cfg['model_path'])
    kast = KalmanTracker(matcher=matcher, history_len=cfg['history_len'],
                         score_threshold=cfg['kast_thresh'], max_miss_count=5)

    # 纯匈牙利
    hung = HungarianTracker(history_len=cfg['history_len'],
                             dist_gate=cfg['dist_gate_hung'], max_miss=5)

    # 最近邻
    nn = NearestNeighborTracker(history_len=cfg['history_len'],
                                 distance_threshold=cfg['dist_gate_nn'], max_miss_count=5)

    # PDA
    pda = PDATracker(history_len=cfg['history_len'], detection_prob=0.95,
                     false_alarm_rate=0.1, gate_threshold=9.21,
                     max_miss_count=5, surveillance_volume=1_000_000)

    # JPDA
    jpda = JPDATracker(history_len=cfg['history_len'], detection_prob=0.95,
                       false_alarm_rate=0.1, gate_threshold=9.21,
                       max_miss_count=5, surveillance_volume=1_000_000,
                       max_hypotheses=200)

    return {
        'KAST-Net': (kast,  True),   # (tracker, use_kast)
        '匈牙利算法': (hung, False),
        'NN':        (nn,   False),
        'PDA':       (pda,  False),
        'JPDA':      (jpda, False),
    }


# ══════════════════════════════════════════════════════
# 主评估循环
# ══════════════════════════════════════════════════════
def run_comparison(cfg):
    raw  = np.load(cfg['test_data'], allow_pickle=True)
    trajs_all = raw['true_trajectories']
    meas_all  = raw['measurements']
    n_sc = min(cfg['num_scenarios'], len(trajs_all))
    nf   = cfg['eval_frames']

    trackers = build_trackers(cfg)
    algo_names = list(trackers.keys())

    # 存储结构
    ospa_curves = {n: np.full((n_sc, nf), cfg['ospa_c']) for n in algo_names}
    loc_curves  = {n: np.full((n_sc, nf), cfg['ospa_c']) for n in algo_names}
    card_curves = {n: np.zeros((n_sc, nf)) for n in algo_names}
    mota_res    = {n: [] for n in algo_names}

    print(f"\n  开始评估（{n_sc} 个场景，{nf} 帧）...")

    for sc_idx in tqdm(range(n_sc), desc="  场景"):
        traj = trajs_all[sc_idx]
        meas = meas_all[sc_idx]

        for name, (tracker, use_kast) in trackers.items():
            try:
                ov, lv, cv = run_one_scenario(tracker, traj, meas, cfg, use_kast)
                ospa_curves[name][sc_idx] = ov
                loc_curves[name][sc_idx]  = lv
                card_curves[name][sc_idx] = cv
            except Exception as e:
                print(f"\n    [警告] 场景{sc_idx} {name} OSPA 出错: {e}")

        # MOTA/MOTP（仅在前几个场景计算，避免太慢）
        if sc_idx < min(n_sc, 10):
            for name, (tracker, use_kast) in trackers.items():
                try:
                    m = compute_mota_motp(tracker, traj, meas, cfg, use_kast)
                    mota_res[name].append(m)
                except Exception as e:
                    print(f"\n    [警告] 场景{sc_idx} {name} MOTA 出错: {e}")

    # 汇总统计
    summary = {}
    for name in algo_names:
        mc = ospa_curves[name].mean(axis=0)
        ml = loc_curves[name].mean(axis=0)
        mcd= card_curves[name].mean(axis=0)
        mr = mota_res[name]
        summary[name] = {
            'mean_ospa':  float(mc.mean()),
            'std_ospa':   float(mc.std()),
            'mean_loc':   float(ml.mean()),
            'mean_card':  float(mcd.mean()),
            'mean_curve': mc,
            'loc_curve':  ml,
            'card_curve': mcd,
            'mota':   float(np.mean([r['mota'] for r in mr]))   if mr else 0.0,
            'motp':   float(np.mean([r['motp'] for r in mr]))   if mr else 0.0,
            'prec':   float(np.mean([r['precision'] for r in mr])) if mr else 0.0,
            'rec':    float(np.mean([r['recall'] for r in mr]))    if mr else 0.0,
        }
        print(f"  {name:<10} OSPA={summary[name]['mean_ospa']:.2f}  "
              f"Loc={summary[name]['mean_loc']:.2f}  "
              f"Card={summary[name]['mean_card']:.2f}  "
              f"MOTA={summary[name]['mota']:.4f}")

    return summary, ospa_curves


# ══════════════════════════════════════════════════════
# 可视化：OSPA 曲线对比图
# ══════════════════════════════════════════════════════
def plot_ospa_curves(summary, cfg):
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    F  = np.arange(1, cfg['eval_frames'] + 1)
    c  = cfg['ospa_c']

    # 左图：OSPA 均值曲线
    ax = axes[0]
    for name, s in summary.items():
        st = ALGO_STYLE[name]
        ax.plot(F, s['mean_curve'], color=st['color'], ls=st['ls'],
                lw=st['lw'], label=f"{name} ({s['mean_ospa']:.2f}m)")
    ax.set_xlim(1, cfg['eval_frames']); ax.set_ylim(0, c * 1.05)
    ax.set_xlabel('帧编号', fontsize=12); ax.set_ylabel('OSPA 距离（m）', fontsize=12)
    ax.set_title(f'OSPA 均值曲线对比（前 {cfg["eval_frames"]} 帧）', fontsize=13)
    ax.legend(fontsize=10, loc='upper right'); ax.grid(True, alpha=0.3)

    # 右图：Loc / Card 分解（只画均值水平线，让图更清晰）
    ax = axes[1]
    x  = np.arange(len(summary))
    w  = 0.28
    names = list(summary.keys())
    colors = [ALGO_STYLE[n]['color'] for n in names]

    bars_ospa = ax.bar(x - w, [summary[n]['mean_ospa']  for n in names],
                        w, label='OSPA',       color=colors, alpha=0.85)
    bars_loc  = ax.bar(x,     [summary[n]['mean_loc']   for n in names],
                        w, label='Loc Error',  color=colors, alpha=0.50)
    bars_card = ax.bar(x + w, [summary[n]['mean_card']  for n in names],
                        w, label='Card Error', color=colors, alpha=0.30)

    # 数值标注
    for bar in bars_ospa:
        h = bar.get_height()
        ax.text(bar.get_x()+bar.get_width()/2, h+0.5, f'{h:.1f}',
                ha='center', va='bottom', fontsize=8.5)

    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=10)
    ax.set_ylabel('误差（m）', fontsize=12)
    ax.set_title('OSPA / Loc / Card 误差对比', fontsize=13)
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    out = os.path.join(cfg['output_dir'], 'comparison_ospa_curves.png')
    plt.savefig(out, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  OSPA 曲线图 → {out}")


# ══════════════════════════════════════════════════════
# 可视化：MOTA / MOTP / Precision / Recall 柱状图
# ══════════════════════════════════════════════════════
def plot_mota_bar(summary, cfg):
    metrics = ['mota', 'prec', 'rec']
    labels  = ['MOTA', 'Precision', 'Recall']
    names   = list(summary.keys())
    colors  = [ALGO_STYLE[n]['color'] for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, metric, label in zip(axes, metrics, labels):
        vals = [summary[n][metric] for n in names]
        bars = ax.bar(names, vals, color=colors, alpha=0.82, edgecolor='white', linewidth=1.0)
        # 突出 KAST-Net
        bars[0].set_edgecolor('#8B1512'); bars[0].set_linewidth(2.0)
        # 数值标注
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                    f'{v:.4f}', ha='center', va='bottom', fontsize=9)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel(label, fontsize=12); ax.set_title(label + ' 对比', fontsize=13)
        ax.tick_params(axis='x', rotation=15, labelsize=10)
        ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle('各算法 MOTA / Precision / Recall 对比', fontsize=14, fontweight='bold')
    plt.tight_layout()
    out = os.path.join(cfg['output_dir'], 'comparison_bar.png')
    plt.savefig(out, dpi=150, bbox_inches='tight'); plt.close()
    print(f"  柱状图     → {out}")


# ══════════════════════════════════════════════════════
# 输出 CSV 表格（论文直接用）
# ══════════════════════════════════════════════════════
def save_table(summary, cfg):
    path = os.path.join(cfg['output_dir'], 'comparison_table.csv')
    fields = ['算法', 'OSPA↓(m)', 'Loc↓(m)', 'Card↓(m)', 'MOTA↑', 'MOTP↓(m)', 'Precision↑', 'Recall↑']
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(fields)
        for name, s in summary.items():
            marker = '★' if name == 'KAST-Net' else ''
            w.writerow([
                f"{marker}{name}",
                f"{s['mean_ospa']:.4f}",
                f"{s['mean_loc']:.4f}",
                f"{s['mean_card']:.4f}",
                f"{s['mota']:.4f}",
                f"{s['motp']:.4f}",
                f"{s['prec']:.4f}",
                f"{s['rec']:.4f}",
            ])
    print(f"  对比表格   → {path}")


# ══════════════════════════════════════════════════════
# 终端打印对齐表（运行结束后一眼看清楚）
# ══════════════════════════════════════════════════════
def print_table(summary):
    hdr = f"{'算法':<12} {'OSPA↓':>8} {'Loc↓':>8} {'Card↓':>8} {'MOTA↑':>8} {'Prec↑':>8} {'Rec↑':>8}"
    sep = "─" * len(hdr)
    print("\n" + sep)
    print(hdr)
    print(sep)
    for name, s in summary.items():
        flag = '★' if name == 'KAST-Net' else ' '
        print(f"{flag}{name:<11} "
              f"{s['mean_ospa']:>8.4f} "
              f"{s['mean_loc']:>8.4f} "
              f"{s['mean_card']:>8.4f} "
              f"{s['mota']:>8.4f} "
              f"{s['prec']:>8.4f} "
              f"{s['rec']:>8.4f}")
    print(sep + "\n")


# ══════════════════════════════════════════════════════
# 主函数
# ══════════════════════════════════════════════════════
def main():
    import csv as _csv
    global csv; csv = _csv        # 让内层函数用同一个 csv 模块

    print("\n" + "█"*55)
    print("  KAST-Net vs 经典算法  对比实验")
    print("█"*55)
    print(f"  设备  : {CFG['device']}")
    print(f"  场景数: {CFG['num_scenarios']}  |  帧数: {CFG['eval_frames']}")
    print(f"  输出  : {CFG['output_dir']}/")

    if not os.path.exists(CFG['model_path']):
        print(f"\n[错误] 找不到模型: {CFG['model_path']}")
        return

    summary, ospa_curves = run_comparison(CFG)

    print("\n" + "="*55)
    print("  生成图表与表格")
    print("="*55)
    plot_ospa_curves(summary, CFG)
    plot_mota_bar(summary, CFG)
    save_table(summary, CFG)
    print_table(summary)

    print("  所有文件已保存至:", CFG['output_dir'])
    print("█"*55 + "\n")


if __name__ == '__main__':
    import csv
    main()
