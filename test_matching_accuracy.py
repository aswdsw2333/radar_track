"""
test_matching_accuracy.py  —  KAST-Net 匹配精度 + OSPA 综合测试
修复：
  1. Dataset 改用预计算索引表，彻底消除 while 循环卡死问题
  2. 抑制 utils.track_scenario 的大量 print 输出
  3. NpzFile.get() 兼容性改为 try/except
运行：
  cd "E:\\tracker_radar _improved_6.10"
  python test_matching_accuracy.py
"""
import os, sys, csv, io, contextlib
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from pylab import mpl

mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei']
mpl.rcParams['axes.unicode_minus'] = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from TransformerDA import TransformerMatcherWithTraining
from Tracker import KalmanTracker
from ospa_distance import ospa_distance, ospa_over_time
from utils import track_scenario

# ══════════════════════════════════════════════════════
# 配置
# ══════════════════════════════════════════════════════
CFG = {
    'model_path':       'models/best_model.pt',
    'test_data':        'dense_crossing_datasets/dense_crossing_test.npz',
    'output_dir':       'results/matching_test',
    'device':           'cuda' if torch.cuda.is_available() else 'cpu',
    'history_len':      4,
    'state_dim':        4,
    'max_measurements': 20,
    'max_tracks':       5,
    'd_model':          64,
    'num_layers':       2,
    'num_scenarios':    10,
    'eval_frames':      50,
    'ospa_c':           100.0,
    'ospa_p':           1,
    'match_thresh':     0.3,
}
os.makedirs(CFG['output_dir'], exist_ok=True)

# ══════════════════════════════════════════════════════
# 工具：静默捕获 print 输出
# ══════════════════════════════════════════════════════
@contextlib.contextmanager
def suppress_stdout():
    """屏蔽函数内部的 print，避免 track_scenario 刷屏卡速"""
    old = sys.stdout
    sys.stdout = io.StringIO()
    try:
        yield
    finally:
        sys.stdout = old

# ══════════════════════════════════════════════════════
# Dataset — 预计算索引表，彻底避免 while 循环卡死
# ══════════════════════════════════════════════════════
class MTTDataset(Dataset):
    def __init__(self, data_path, history_len=4, state_dim=4,
                 max_measurements=20, max_tracks=5):
        raw = np.load(data_path, allow_pickle=True)
        self.hl = history_len
        self.sd = state_dim
        self.mm = max_measurements
        self.mt = max_tracks

        true_traj = raw['true_trajectories']   # object array of scenarios
        meas_all  = raw['measurements']

        # 安全获取关联矩阵（兼容无此键的数据集）
        try:
            assoc_all = raw['association_matrices']
        except KeyError:
            assoc_all = None

        # 预先把每个场景的数据解包到列表，避免懒加载延迟
        self.scenarios = []
        for i in range(len(true_traj)):
            sc = {
                'trajs': list(true_traj[i]),          # list of np arrays
                'meas':  list(meas_all[i]),            # list of frames
                'assoc': list(assoc_all[i]) if assoc_all is not None else None,
            }
            self.scenarios.append(sc)

        # 预计算 (scenario_idx, t) 映射表 —— 彻底消除 while 循环
        self.index_map = []
        for sc_idx, sc in enumerate(self.scenarios):
            n_frames = len(sc['meas'])
            for t in range(history_len, n_frames):
                self.index_map.append((sc_idx, t))

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        sc_idx, t = self.index_map[idx]
        sc    = self.scenarios[sc_idx]
        trajs = sc['trajs']
        meas  = sc['meas']
        n_tgt = len(trajs)

        # 轨迹历史
        padded_tracks = np.zeros((self.mt, self.hl * self.sd), dtype=np.float32)
        track_mask    = np.zeros(self.mt, dtype=np.float32)
        actual_t      = min(n_tgt, self.mt)
        for i in range(actual_t):
            for j in range(self.hl):
                ht = t - self.hl + j
                if ht < len(trajs[i]):
                    padded_tracks[i, j*self.sd:(j+1)*self.sd] = trajs[i][ht]
        track_mask[:actual_t] = 1.0

        # 量测
        raw_m = np.array(meas[t]) if len(meas[t]) > 0 else np.zeros((0, self.sd), dtype=np.float32)
        if raw_m.ndim == 2 and raw_m.shape[1] == 2 and self.sd == 4:
            raw_m = np.pad(raw_m, ((0, 0), (0, 2)))
        padded_meas = np.zeros((self.mm, self.sd), dtype=np.float32)
        meas_mask   = np.zeros(self.mm, dtype=np.float32)
        actual_m    = min(len(raw_m), self.mm)
        if actual_m > 0:
            padded_meas[:actual_m] = raw_m[:actual_m]
            meas_mask[:actual_m]   = 1.0

        # GT 关联矩阵
        assoc_mat = np.zeros((self.mt, self.mm), dtype=np.float32)
        if sc['assoc'] is not None:
            raw_a = np.array(sc['assoc'][t])
            vt = min(raw_a.shape[0], self.mt)
            vm = min(raw_a.shape[1], self.mm)
            assoc_mat[:vt, :vm] = raw_a[:vt, :vm]

        return (torch.from_numpy(padded_tracks),
                torch.from_numpy(padded_meas),
                torch.from_numpy(track_mask),
                torch.from_numpy(meas_mask).bool(),
                torch.from_numpy(assoc_mat))


# ══════════════════════════════════════════════════════
# 阶段1：匹配精度
# ══════════════════════════════════════════════════════
def evaluate_matching_accuracy(matcher, data_path, cfg):
    print("\n" + "="*55)
    print("  [阶段 1]  网络匹配精度评估")
    print("="*55)

    ds = MTTDataset(data_path,
                    history_len=cfg['history_len'],
                    state_dim=cfg['state_dim'],
                    max_measurements=cfg['max_measurements'],
                    max_tracks=cfg['max_tracks'])
    print(f"  数据集样本数: {len(ds)}")

    loader = DataLoader(ds, batch_size=256, shuffle=False,
                        num_workers=0, pin_memory=False)

    matcher.model.eval()
    dev = torch.device(cfg['device'])
    all_probs, all_targets, all_masks = [], [], []
    frame_accs = []

    with torch.no_grad():
        for tracks, meas, t_mask, m_mask, gt_assoc in tqdm(loader, desc="  批次评估"):
            tracks   = tracks.to(dev)
            meas     = meas.to(dev)
            t_mask   = t_mask.to(dev).bool()
            m_mask   = m_mask.to(dev).bool()
            gt_assoc = gt_assoc.to(dev)

            pred_P  = matcher.model(tracks, meas, t_mask, m_mask)
            B, N, M = gt_assoc.shape
            prob_nm = pred_P[:, :N, :M]
            valid   = t_mask.unsqueeze(2) & m_mask.unsqueeze(1)

            all_probs.append(prob_nm.cpu().numpy())
            all_targets.append(gt_assoc.cpu().numpy())
            all_masks.append(valid.cpu().numpy())

            # 逐样本帧级分配准确率
            prob_np = prob_nm.cpu().numpy()
            gt_np   = gt_assoc.cpu().numpy()
            tm_np   = t_mask.cpu().numpy()
            mm_np   = m_mask.cpu().numpy()
            for b in range(B):
                n_t = int(tm_np[b].sum())
                n_m = int(mm_np[b].sum())
                if n_t == 0 or n_m == 0:
                    continue
                ps  = prob_np[b, :n_t, :n_m]
                gs  = gt_np[b, :n_t, :n_m]
                tot = int(gs.sum())
                if tot == 0:
                    continue
                row, col = linear_sum_assignment(-ps)
                hit = sum(1 for r, c in zip(row, col)
                          if ps[r, c] >= cfg['match_thresh'] and gs[r, c] == 1)
                frame_accs.append(hit / tot)

    flat_p   = np.concatenate([p.flatten() for p in all_probs])
    flat_t   = np.concatenate([t.flatten() for t in all_targets])
    flat_m   = np.concatenate([m.flatten() for m in all_masks])
    vidx     = np.where(flat_m)[0]
    vp, vt   = flat_p[vidx], flat_t[vidx]

    ap        = average_precision_score(vt, vp) if vt.sum() > 0 else 0.0
    hard      = (vp >= cfg['match_thresh']).astype(float)
    tp = ((hard == 1) & (vt == 1)).sum()
    fp = ((hard == 1) & (vt == 0)).sum()
    fn = ((hard == 0) & (vt == 1)).sum()
    prec = tp / max(1, tp + fp)
    rec  = tp / max(1, tp + fn)
    f1   = 2 * prec * rec / max(1e-8, prec + rec)
    fa   = float(np.mean(frame_accs)) if frame_accs else 0.0

    print(f"\n  ▶ AP (Average Precision)   : {ap:.4f}")
    print(f"  ▶ Precision @{cfg['match_thresh']}            : {prec:.4f}")
    print(f"  ▶ Recall    @{cfg['match_thresh']}            : {rec:.4f}")
    print(f"  ▶ F1-Score                 : {f1:.4f}")
    print(f"  ▶ Frame Assignment Acc     : {fa:.4f}")
    print(f"  ▶ TP={int(tp)}  FP={int(fp)}  FN={int(fn)}")

    return {'ap': ap, 'precision': prec, 'recall': rec, 'f1': f1,
            'frame_acc': fa, 'tp': int(tp), 'fp': int(fp), 'fn': int(fn),
            'all_probs': vp, 'all_targets': vt}


# ══════════════════════════════════════════════════════
# 阶段2：OSPA（前 50 帧）
# ══════════════════════════════════════════════════════
def evaluate_ospa_50frames(matcher, data_path, cfg):
    print("\n" + "="*55)
    print("  [阶段 2]  OSPA 距离（前 50 帧）")
    print("="*55)

    raw  = np.load(data_path, allow_pickle=True)
    trajs_all = raw['true_trajectories']
    meas_all  = raw['measurements']
    n_sc = min(cfg['num_scenarios'], len(trajs_all))

    tracker = KalmanTracker(
        matcher=matcher,
        history_len=cfg['history_len'],
        score_threshold=cfg['match_thresh'],
        max_miss_count=5,
    )

    ospa_mat = np.full((n_sc, cfg['eval_frames']), cfg['ospa_c'])
    loc_mat  = np.full((n_sc, cfg['eval_frames']), cfg['ospa_c'])
    card_mat = np.zeros((n_sc, cfg['eval_frames']))
    stats    = []

    for i in tqdm(range(n_sc), desc="  场景跟踪"):
        traj = trajs_all[i]
        meas = meas_all[i]

        # 抑制 track_scenario 的大量 print
        with suppress_stdout():
            results = track_scenario(tracker, traj, meas, cfg['history_len'])
        results = results[:cfg['eval_frames']]

        ov, lv, cv = ospa_over_time(
            results, traj, cfg['history_len'],
            c=cfg['ospa_c'], p=cfg['ospa_p'])

        n = min(len(ov), cfg['eval_frames'])
        ospa_mat[i, :n] = ov[:n]
        loc_mat[i, :n]  = lv[:n]
        card_mat[i, :n] = cv[:n]

        mo, ml, mc = float(np.mean(ov[:n])), float(np.mean(lv[:n])), float(np.mean(cv[:n]))
        stats.append({'scenario': i, 'mean_ospa': mo, 'mean_loc': ml, 'mean_card': mc})
        print(f"  场景 {i:2d} | OSPA={mo:6.2f}  Loc={ml:6.2f}  Card={mc:6.2f}")

    mc = ospa_mat.mean(axis=0)
    sc = ospa_mat.std(axis=0)
    ml = loc_mat.mean(axis=0)
    mcd= card_mat.mean(axis=0)

    res = {'mean_ospa': float(mc.mean()), 'std_ospa': float(sc.mean()),
           'mean_loc':  float(ml.mean()),  'mean_card': float(mcd.mean()),
           'mean_curve': mc, 'std_curve': sc,
           'mean_loc_curve': ml, 'mean_card_curve': mcd,
           'all_ospa_curves': ospa_mat, 'scenario_stats': stats}

    print(f"\n  ▶ 平均 OSPA（{cfg['eval_frames']}帧）  : {res['mean_ospa']:.4f} m")
    print(f"  ▶ 平均 Loc Error         : {res['mean_loc']:.4f} m")
    print(f"  ▶ 平均 Card Error        : {res['mean_card']:.4f} m")
    return res


# ══════════════════════════════════════════════════════
# 阶段3：可视化
# ══════════════════════════════════════════════════════
def plot_summary(mr, or_, cfg):
    fig = plt.figure(figsize=(18, 12))
    gs  = gridspec.GridSpec(2, 3, hspace=0.42, wspace=0.35)
    F   = np.arange(1, cfg['eval_frames'] + 1)
    c   = cfg['ospa_c']

    # (A) OSPA 曲线
    ax = fig.add_subplot(gs[0, :2])
    mc, sc = or_['mean_curve'], or_['std_curve']
    ax.fill_between(F, mc - sc, mc + sc, alpha=0.18, color='steelblue', label='±1σ')
    ax.plot(F, mc,                      color='steelblue', lw=2.0, label='平均 OSPA')
    ax.plot(F, or_['mean_loc_curve'],   color='seagreen',  lw=1.5, ls='--', label='Loc 误差')
    ax.plot(F, or_['mean_card_curve'],  color='tomato',    lw=1.5, ls='--', label='Card 误差')
    ax.axhline(mc.mean(), color='steelblue', lw=1.0, ls=':', alpha=0.6)
    ax.text(cfg['eval_frames']*0.97, mc.mean()+1.5,
            f"均值 {mc.mean():.2f}m", ha='right', fontsize=9, color='steelblue')
    ax.set_xlim(1, cfg['eval_frames']); ax.set_ylim(0, c * 1.05)
    ax.set_xlabel('帧编号', fontsize=11); ax.set_ylabel('OSPA（m）', fontsize=11)
    ax.set_title(f'OSPA 曲线（{cfg["eval_frames"]} 帧，{len(or_["scenario_stats"])} 场景均值）', fontsize=12)
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3)

    # (B) 热力图
    ax = fig.add_subplot(gs[0, 2])
    mat = or_['all_ospa_curves']
    im  = ax.imshow(mat, aspect='auto', cmap='YlOrRd', vmin=0, vmax=c,
                    origin='upper', extent=[1, cfg['eval_frames'], mat.shape[0]+.5, .5])
    plt.colorbar(im, ax=ax, label='OSPA（m）')
    ax.set_xlabel('帧', fontsize=10); ax.set_ylabel('场景', fontsize=10)
    ax.set_title('各场景 OSPA 热力图', fontsize=11)
    ax.set_yticks(range(1, mat.shape[0]+1))

    # (C) PR 曲线
    ax = fig.add_subplot(gs[1, 0])
    p_arr, r_arr, _ = precision_recall_curve(mr['all_targets'], mr['all_probs'])
    ax.plot(r_arr, p_arr, lw=2, color='darkorange')
    ax.fill_between(r_arr, p_arr, alpha=0.15, color='darkorange')
    ax.scatter([mr['recall']], [mr['precision']], zorder=5, color='red', s=80,
               label=f"@thr={cfg['match_thresh']}")
    ax.set_xlabel('Recall', fontsize=11); ax.set_ylabel('Precision', fontsize=11)
    ax.set_title(f'PR 曲线  (AP={mr["ap"]:.4f})', fontsize=12)
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.05)
    ax.legend(fontsize=10); ax.grid(True, alpha=0.3)

    # (D) 概率分布
    ax = fig.add_subplot(gs[1, 1])
    bins = np.linspace(0, 1, 40)
    ax.hist(mr['all_probs'][mr['all_targets']==0], bins=bins, alpha=0.55,
            color='steelblue', label='GT=0（非匹配）', density=True)
    ax.hist(mr['all_probs'][mr['all_targets']==1], bins=bins, alpha=0.65,
            color='tomato',    label='GT=1（匹配）',  density=True)
    ax.axvline(cfg['match_thresh'], color='black', ls='--', lw=1.2,
               label=f'阈值 {cfg["match_thresh"]}')
    ax.set_xlabel('输出概率', fontsize=11); ax.set_ylabel('密度', fontsize=11)
    ax.set_title('正/负样本概率分布', fontsize=12)
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

    # (E) 指标卡
    ax = fig.add_subplot(gs[1, 2]); ax.axis('off')
    lines = [
        ("━━ 匹配精度 ━━",                  'black',      12, 'bold'),
        ("AP",                               '#444',       11, 'normal'),
        (f"  {mr['ap']:.4f}",               'darkorange', 15, 'bold'),
        (f"Precision @{cfg['match_thresh']}",'#444',       11, 'normal'),
        (f"  {mr['precision']:.4f}",        'steelblue',  15, 'bold'),
        (f"Recall @{cfg['match_thresh']}",  '#444',       11, 'normal'),
        (f"  {mr['recall']:.4f}",           'steelblue',  15, 'bold'),
        ("F1",                               '#444',       11, 'normal'),
        (f"  {mr['f1']:.4f}",               'seagreen',   15, 'bold'),
        ("Frame Assign Acc",                 '#444',       11, 'normal'),
        (f"  {mr['frame_acc']:.4f}",        'seagreen',   15, 'bold'),
        ("",                                 'black',       7, 'normal'),
        (f"━━ OSPA（{cfg['eval_frames']}帧）━━", 'black', 12, 'bold'),
        ("Mean OSPA",                        '#444',       11, 'normal'),
        (f"  {or_['mean_ospa']:.4f} m",     'tomato',     15, 'bold'),
        ("Mean Loc Error",                   '#444',       11, 'normal'),
        (f"  {or_['mean_loc']:.4f} m",      'tomato',     15, 'bold'),
        ("Mean Card Error",                  '#444',       11, 'normal'),
        (f"  {or_['mean_card']:.4f} m",     'tomato',     15, 'bold'),
    ]
    y = 0.97
    for txt, col, fs, fw in lines:
        ax.text(0.05, y, txt, transform=ax.transAxes,
                fontsize=fs, color=col, fontweight=fw, va='top')
        y -= 0.048

    fig.suptitle('KAST-Net  匹配精度 & OSPA 综合测试报告',
                 fontsize=14, fontweight='bold', y=0.99)
    out = os.path.join(cfg['output_dir'], 'matching_ospa_report.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  综合报告图 → {out}")


def plot_per_scenario(or_, cfg):
    n    = len(or_['scenario_stats'])
    F    = np.arange(1, cfg['eval_frames'] + 1)
    mat  = or_['all_ospa_curves']
    cols = 2; rows = (n + 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.4 * rows))
    axes = axes.flatten() if n > 1 else [axes]
    for i, st in enumerate(or_['scenario_stats']):
        ax = axes[i]
        ax.plot(F, mat[i], color='steelblue', lw=1.8)
        ax.axhline(st['mean_ospa'], color='tomato', ls='--', lw=1.2,
                   label=f"均值 {st['mean_ospa']:.2f}m")
        ax.fill_between(F, mat[i], alpha=0.12, color='steelblue')
        ax.set_ylim(0, cfg['ospa_c'] * 1.05)
        ax.set_xlabel('帧', fontsize=9); ax.set_ylabel('OSPA (m)', fontsize=9)
        ax.set_title(f"场景{st['scenario']:02d}  "
                     f"OSPA={st['mean_ospa']:.2f}  "
                     f"Loc={st['mean_loc']:.2f}  "
                     f"Card={st['mean_card']:.2f}", fontsize=9)
        ax.legend(fontsize=8); ax.grid(True, alpha=0.25)
    for j in range(i+1, len(axes)):
        axes[j].axis('off')
    fig.suptitle(f'各场景 OSPA（前 {cfg["eval_frames"]} 帧）', fontsize=12, fontweight='bold')
    plt.tight_layout()
    out = os.path.join(cfg['output_dir'], 'per_scenario_ospa.png')
    plt.savefig(out, dpi=130, bbox_inches='tight'); plt.close()
    print(f"  逐场景图  → {out}")


def save_csv(mr, or_, cfg):
    # 逐帧 OSPA
    path = os.path.join(cfg['output_dir'], 'ospa_per_frame.csv')
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['frame', 'mean_ospa', 'std_ospa', 'mean_loc', 'mean_card'])
        for i in range(cfg['eval_frames']):
            w.writerow([i+1,
                        f"{or_['mean_curve'][i]:.4f}",
                        f"{or_['std_curve'][i]:.4f}",
                        f"{or_['mean_loc_curve'][i]:.4f}",
                        f"{or_['mean_card_curve'][i]:.4f}"])
    print(f"  逐帧 OSPA → {path}")

    # 综合指标
    path2 = os.path.join(cfg['output_dir'], 'summary_metrics.csv')
    with open(path2, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['metric', 'value'])
        for k, v in [
            ('AP',                          f"{mr['ap']:.4f}"),
            (f'Precision@{cfg["match_thresh"]}', f"{mr['precision']:.4f}"),
            (f'Recall@{cfg["match_thresh"]}',    f"{mr['recall']:.4f}"),
            ('F1',                          f"{mr['f1']:.4f}"),
            ('Frame_Assign_Acc',            f"{mr['frame_acc']:.4f}"),
            ('Mean_OSPA_50f',               f"{or_['mean_ospa']:.4f}"),
            ('Mean_Loc_50f',                f"{or_['mean_loc']:.4f}"),
            ('Mean_Card_50f',               f"{or_['mean_card']:.4f}"),
        ]:
            w.writerow([k, v])
    print(f"  综合指标  → {path2}")


# ══════════════════════════════════════════════════════
# 主函数
# ══════════════════════════════════════════════════════
def main():
    print("\n" + "█"*55)
    print("  KAST-Net  匹配精度 & OSPA 综合测试")
    print("█"*55)
    print(f"  设备 : {CFG['device']}")
    print(f"  模型 : {CFG['model_path']}")
    print(f"  数据 : {CFG['test_data']}")

    if not os.path.exists(CFG['model_path']):
        print(f"\n[错误] 找不到模型: {CFG['model_path']}")
        return

    matcher = TransformerMatcherWithTraining(
        state_dim=CFG['state_dim'],
        history_len=CFG['history_len'],
        d_model=CFG['d_model'],
        num_layers=CFG['num_layers'],
        max_measurements=CFG['max_measurements'],
        max_tracks=CFG['max_tracks'],
        device=CFG['device'],
    )
    matcher.load_model(CFG['model_path'])
    print("  ✓ 模型加载成功\n")

    mr  = evaluate_matching_accuracy(matcher, CFG['test_data'], CFG)
    or_ = evaluate_ospa_50frames(matcher, CFG['test_data'], CFG)

    print("\n" + "="*55)
    print("  [阶段 3]  可视化 & 保存")
    print("="*55)
    plot_summary(mr, or_, CFG)
    plot_per_scenario(or_, CFG)
    save_csv(mr, or_, CFG)

    print("\n" + "█"*55)
    print("  最终结果")
    print("█"*55)
    print(f"  ┌──────────────────────────────────────┐")
    print(f"  │  匹配精度                            │")
    print(f"  │  AP                = {mr['ap']:.4f}          │")
    print(f"  │  Precision @{CFG['match_thresh']}  = {mr['precision']:.4f}          │")
    print(f"  │  Recall    @{CFG['match_thresh']}  = {mr['recall']:.4f}          │")
    print(f"  │  F1                = {mr['f1']:.4f}          │")
    print(f"  │  Frame Assign Acc  = {mr['frame_acc']:.4f}          │")
    print(f"  ├──────────────────────────────────────┤")
    print(f"  │  OSPA（前 {CFG['eval_frames']} 帧）                   │")
    print(f"  │  Mean OSPA         = {or_['mean_ospa']:.4f} m        │")
    print(f"  │  Mean Loc Error    = {or_['mean_loc']:.4f} m        │")
    print(f"  │  Mean Card Error   = {or_['mean_card']:.4f} m        │")
    print(f"  └──────────────────────────────────────┘")
    print(f"\n  输出目录: {CFG['output_dir']}/")
    print("█"*55 + "\n")


if __name__ == '__main__':
    main()
