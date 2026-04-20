"""
attention_visualizer.py
=======================
KAST-Net 注意力权重可视化工具（独立可选模块）

设计原则：
  - 完全独立于训练/测试主流程，可随时开关
  - 不修改任何核心文件，只读调用 predict_with_attn
  - 支持四种可视化：概率矩阵热力图、交叉注意力图、场景叠加图、多层对比图

使用方式（两种开关方式）：
  方式A：命令行参数
    python attention_visualizer.py --enable              # 启用
    python attention_visualizer.py --disable             # 提示已禁用直接退出
  方式B：配置字典
    VIS_CFG['enabled'] = True/False
"""
import os, sys, argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from pylab import mpl

mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei']
mpl.rcParams['axes.unicode_minus'] = False

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ══════════════════════════════════════════════════════
# 配置（可视化的总开关 + 参数）
# ══════════════════════════════════════════════════════
VIS_CFG = {
    'enabled':        True,   # ★ 总开关：设 False 则直接退出，不做任何事
    'model_path':     'models/best_model.pt',
    'test_data':      'dense_crossing_datasets/dense_crossing_test.npz',
    'output_dir':     'results/attention_vis',
    'device':         'cuda' if torch.cuda.is_available() else 'cpu',
    # 数据参数
    'history_len':    4,
    'state_dim':      4,
    'max_measurements': 20,
    'max_tracks':     5,
    # 模型参数（需与训练时一致）
    'd_model':        64,
    'num_layers':     2,
    'bidirectional':  True,   # 若模型是单向训练的，改为 False
    # 可视化参数
    'scenario_idx':   0,      # 选哪个测试场景
    'frames':         [10, 20, 30, 40],   # 选哪几帧可视化
    'save_each_frame': True,  # 每帧单独保存
    'save_overview':   True,  # 保存多帧总览图
}


# ══════════════════════════════════════════════════════
# 1. 加载模型 + 数据，获取某一帧的注意力信息
# ══════════════════════════════════════════════════════
def get_frame_attention(matcher, trajectories, measurements, t, cfg):
    """
    提取第 t 帧的轨迹历史 + 量测，调用 predict_with_attn 返回注意力。
    返回：tracks_hist, meas_t, probs [N×M], attn_info (dict)
    """
    hl = cfg['history_len']
    sd = cfg['state_dim']
    mt = cfg['max_tracks']
    mm = cfg['max_measurements']
    n_tgt = len(trajectories)

    # 轨迹历史 [max_tracks, hl*sd]
    tracks = np.zeros((mt, hl * sd))
    for i in range(min(n_tgt, mt)):
        for j in range(hl):
            ht = t - hl + j
            if 0 <= ht < len(trajectories[i]):
                tracks[i, j*sd:(j+1)*sd] = trajectories[i][ht]

    # 量测 [max_meas, sd]
    cur_meas = np.array(measurements[t]) if len(measurements[t]) > 0 else np.zeros((0, sd))
    if cur_meas.ndim == 2 and cur_meas.shape[1] == 2:
        cur_meas = np.pad(cur_meas, ((0,0),(0, sd-2)))
    padded_meas = np.zeros((mm, sd))
    n_m = min(len(cur_meas), mm)
    if n_m > 0:
        padded_meas[:n_m] = cur_meas[:n_m]

    probs, attn_info = matcher.predict_with_attn(tracks, padded_meas)
    return {
        'tracks_hist': tracks,
        'measurements': padded_meas,
        'probs':        probs,                       # [N, M]
        'attn_info':    attn_info,
        'n_valid_tracks': min(n_tgt, mt),
        'n_valid_meas':   n_m,
        'frame_idx':    t,
    }


# ══════════════════════════════════════════════════════
# 2. 可视化函数 A：概率矩阵热力图
# ══════════════════════════════════════════════════════
def plot_prob_matrix(frame_data, save_path=None, show_full=True):
    """
    绘制 N×M 的 Sinkhorn 概率矩阵热力图。
    show_full=True 时带垃圾桶行列显示完整 (N+1)×(M+1)。
    """
    nt = frame_data['n_valid_tracks']
    nm = frame_data['n_valid_meas']
    if show_full and 'prob_full' in frame_data['attn_info']:
        P = frame_data['attn_info']['prob_full'][0].numpy()
        P = P[:nt+1, :nm+1]
        row_labels = [f'T{i+1}' for i in range(nt)] + ['🗑']
        col_labels = [f'M{i+1}' for i in range(nm)] + ['🗑']
    else:
        P = frame_data['probs'][:nt, :nm]
        row_labels = [f'T{i+1}' for i in range(nt)]
        col_labels = [f'M{i+1}' for i in range(nm)]

    fig, ax = plt.subplots(figsize=(max(6, nm*0.6), max(4, nt*0.6)))
    im = ax.imshow(P, cmap='YlOrRd', aspect='auto', vmin=0, vmax=1)

    # 每个格子标数
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            v = P[i, j]
            color = 'white' if v > 0.5 else 'black'
            ax.text(j, i, f'{v:.2f}', ha='center', va='center',
                    color=color, fontsize=8)

    ax.set_xticks(range(len(col_labels)))
    ax.set_yticks(range(len(row_labels)))
    ax.set_xticklabels(col_labels, fontsize=10)
    ax.set_yticklabels(row_labels, fontsize=10)
    ax.set_xlabel('量测 Measurements', fontsize=11)
    ax.set_ylabel('轨迹 Tracks', fontsize=11)
    ax.set_title(f'Sinkhorn 概率矩阵  (帧 {frame_data["frame_idx"]})', fontsize=12)
    plt.colorbar(im, ax=ax, label='匹配概率')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=140, bbox_inches='tight')
        plt.close()
        print(f"  概率矩阵热力图 → {save_path}")
    else:
        plt.show()


# ══════════════════════════════════════════════════════
# 3. 可视化函数 B：场景叠加图（空间视角展示网络"看哪里"）
# ══════════════════════════════════════════════════════
def plot_scene_attention(frame_data, trajectories, save_path=None,
                          min_prob=0.1):
    """
    在 2D 场景里画：
      - 真实轨迹（彩色实线）
      - 当前帧量测点（灰色×）
      - 轨迹 → 量测的匹配连线（线宽/颜色 ∝ 概率）
    """
    nt = frame_data['n_valid_tracks']
    nm = frame_data['n_valid_meas']
    probs = frame_data['probs'][:nt, :nm]
    t = frame_data['frame_idx']

    fig, ax = plt.subplots(figsize=(10, 9))

    # 真实轨迹
    colors = plt.cm.tab10(np.linspace(0, 1, nt))
    for i in range(nt):
        traj = trajectories[i][:t+1]
        ax.plot(traj[:, 0], traj[:, 1], '-', color=colors[i], lw=1.8,
                alpha=0.85, label=f'T{i+1} 真实轨迹')
        # 当前位置
        ax.scatter(trajectories[i][t, 0], trajectories[i][t, 1],
                   c=[colors[i]], s=120, marker='o', zorder=5,
                   edgecolors='black', linewidths=1.2)
        ax.annotate(f'T{i+1}',
                    (trajectories[i][t, 0], trajectories[i][t, 1]),
                    xytext=(8, 8), textcoords='offset points',
                    fontsize=10, fontweight='bold', color=colors[i])

    # 量测点
    meas_pos = frame_data['measurements'][:nm, :2]
    for j in range(nm):
        ax.scatter(meas_pos[j, 0], meas_pos[j, 1],
                   c='dimgray', s=60, marker='x', zorder=4, lw=1.5)
        ax.annotate(f'M{j+1}', (meas_pos[j, 0], meas_pos[j, 1]),
                    xytext=(6, -12), textcoords='offset points',
                    fontsize=8, color='dimgray')

    # 匹配连线：概率越大线越粗越亮
    for i in range(nt):
        for j in range(nm):
            p = probs[i, j]
            if p < min_prob:
                continue
            t_pos = trajectories[i][t, :2]
            m_pos = meas_pos[j]
            ax.plot([t_pos[0], m_pos[0]], [t_pos[1], m_pos[1]],
                    '-', color=colors[i], lw=0.5 + p * 4.0, alpha=0.3 + p * 0.6,
                    zorder=3)

    ax.set_xlabel('x (m)', fontsize=11)
    ax.set_ylabel('y (m)', fontsize=11)
    ax.set_title(f'场景注意力叠加图  帧 {t}  '
                 f'(显示 P ≥ {min_prob} 的连线，线宽 ∝ 概率)',
                 fontsize=12)
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=140, bbox_inches='tight')
        plt.close()
        print(f"  场景叠加图 → {save_path}")
    else:
        plt.show()


# ══════════════════════════════════════════════════════
# 4. 可视化函数 C：多层交叉注意力对比（展示 GNN 逐层演化）
# ══════════════════════════════════════════════════════
def plot_layer_evolution(frame_data, save_path=None):
    """
    横向排列：每层的 t2m（轨迹查询量测）注意力热力图
    用于展示 GNN 两层之间注意力如何逐步聚焦。
    """
    attn = frame_data['attn_info']['layer_attns']
    if attn is None or len(attn) == 0:
        print("  [跳过] 该模型未返回注意力权重")
        return

    nt = frame_data['n_valid_tracks']
    nm = frame_data['n_valid_meas']
    n_layers = len(attn)

    has_m2t = 'm2t' in attn[0] and attn[0]['m2t'] is not None
    n_rows = 2 if has_m2t else 1

    fig, axes = plt.subplots(n_rows, n_layers,
                              figsize=(5 * n_layers, 4 * n_rows),
                              squeeze=False)

    for li, layer_attn in enumerate(attn):
        # 轨迹→量测
        w_t2m = layer_attn['t2m'][0, :nt, :nm].numpy() \
                if layer_attn['t2m'] is not None else None
        if w_t2m is not None:
            ax = axes[0, li]
            im = ax.imshow(w_t2m, cmap='Blues', aspect='auto', vmin=0)
            ax.set_xticks(range(nm))
            ax.set_xticklabels([f'M{j+1}' for j in range(nm)], fontsize=8)
            ax.set_yticks(range(nt))
            ax.set_yticklabels([f'T{i+1}' for i in range(nt)], fontsize=8)
            ax.set_title(f'Layer {li+1}  T→M  (轨迹查询量测)', fontsize=10)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # 量测→轨迹（双向时才有）
        if has_m2t and layer_attn['m2t'] is not None:
            w_m2t = layer_attn['m2t'][0, :nm, :nt].numpy()
            ax = axes[1, li]
            im = ax.imshow(w_m2t, cmap='Oranges', aspect='auto', vmin=0)
            ax.set_xticks(range(nt))
            ax.set_xticklabels([f'T{j+1}' for j in range(nt)], fontsize=8)
            ax.set_yticks(range(nm))
            ax.set_yticklabels([f'M{i+1}' for i in range(nm)], fontsize=8)
            ax.set_title(f'Layer {li+1}  M→T  (量测查询轨迹)', fontsize=10)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f'GNN 各层注意力权重演化  (帧 {frame_data["frame_idx"]})',
                 fontsize=12, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=140, bbox_inches='tight')
        plt.close()
        print(f"  多层注意力图 → {save_path}")
    else:
        plt.show()


# ══════════════════════════════════════════════════════
# 5. 多帧总览：一张大图展示网络在不同帧的决策过程
# ══════════════════════════════════════════════════════
def plot_multi_frame_overview(all_frames, trajectories, save_path):
    """
    将多帧的场景叠加图拼成一张大图，用于论文展示。
    """
    n = len(all_frames)
    cols = 2
    rows = (n + 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(11 * cols, 9 * rows),
                              squeeze=False)

    for idx, fd in enumerate(all_frames):
        r, c = idx // cols, idx % cols
        ax = axes[r, c]
        nt = fd['n_valid_tracks']
        nm = fd['n_valid_meas']
        probs = fd['probs'][:nt, :nm]
        t = fd['frame_idx']
        colors = plt.cm.tab10(np.linspace(0, 1, nt))

        for i in range(nt):
            traj = trajectories[i][:t+1]
            ax.plot(traj[:, 0], traj[:, 1], '-', color=colors[i], lw=1.6, alpha=0.8)
            ax.scatter(trajectories[i][t, 0], trajectories[i][t, 1],
                       c=[colors[i]], s=80, marker='o', zorder=5,
                       edgecolors='black', linewidths=1.0)

        meas_pos = fd['measurements'][:nm, :2]
        ax.scatter(meas_pos[:, 0], meas_pos[:, 1],
                   c='dimgray', s=40, marker='x', zorder=4)

        for i in range(nt):
            for j in range(nm):
                p = probs[i, j]
                if p < 0.1:
                    continue
                t_pos = trajectories[i][t, :2]
                m_pos = meas_pos[j]
                ax.plot([t_pos[0], m_pos[0]], [t_pos[1], m_pos[1]],
                        '-', color=colors[i], lw=0.3 + p*3.5,
                        alpha=0.25 + p*0.55, zorder=3)

        ax.set_title(f'帧 {t}', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

    for idx in range(n, rows*cols):
        r, c = idx // cols, idx % cols
        axes[r, c].axis('off')

    fig.suptitle('KAST-Net 注意力权重演化 (多帧对比)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=140, bbox_inches='tight')
    plt.close()
    print(f"  多帧总览 → {save_path}")


# ══════════════════════════════════════════════════════
# 6. 主函数
# ══════════════════════════════════════════════════════
def main(cfg=None):
    cfg = cfg if cfg is not None else VIS_CFG

    # ── 总开关检查 ─────────────────────────────────
    if not cfg.get('enabled', False):
        print("  注意力可视化已禁用（VIS_CFG['enabled'] = False）")
        print("  若需启用，请修改配置或传参 --enable")
        return

    from TransformerDA import TransformerMatcherWithTraining

    print("=" * 55)
    print("  KAST-Net 注意力可视化")
    print("=" * 55)
    print(f"  模型 : {cfg['model_path']}")
    print(f"  数据 : {cfg['test_data']}")
    print(f"  输出 : {cfg['output_dir']}")
    print(f"  场景 : {cfg['scenario_idx']}  帧 : {cfg['frames']}")
    print(f"  双向 : {cfg['bidirectional']}")

    os.makedirs(cfg['output_dir'], exist_ok=True)

    # ── 加载模型 ───────────────────────────────────
    if not os.path.exists(cfg['model_path']):
        print(f"\n[错误] 找不到模型: {cfg['model_path']}")
        return

    matcher = TransformerMatcherWithTraining(
        state_dim=cfg['state_dim'], history_len=cfg['history_len'],
        d_model=cfg['d_model'], num_layers=cfg['num_layers'],
        max_measurements=cfg['max_measurements'],
        max_tracks=cfg['max_tracks'],
        bidirectional=cfg['bidirectional'],
        device=cfg['device'],
    )
    try:
        matcher.load_model(cfg['model_path'])
    except Exception as e:
        print(f"\n[错误] 模型加载失败（可能是单向/双向不匹配）: {e}")
        print("  请确保 cfg['bidirectional'] 与训练时一致")
        return
    print("  ✓ 模型加载成功\n")

    # ── 加载数据 ───────────────────────────────────
    data = np.load(cfg['test_data'], allow_pickle=True)
    trajs = data['true_trajectories'][cfg['scenario_idx']]
    meas  = data['measurements'][cfg['scenario_idx']]

    # ── 逐帧提取 + 绘图 ─────────────────────────────
    all_frames = []
    for t in cfg['frames']:
        print(f"[帧 {t}]")
        fd = get_frame_attention(matcher, trajs, meas, t, cfg)
        all_frames.append(fd)

        if cfg['save_each_frame']:
            p1 = os.path.join(cfg['output_dir'], f'frame{t:03d}_prob_matrix.png')
            p2 = os.path.join(cfg['output_dir'], f'frame{t:03d}_scene.png')
            p3 = os.path.join(cfg['output_dir'], f'frame{t:03d}_layers.png')
            plot_prob_matrix(fd, p1)
            plot_scene_attention(fd, trajs, p2)
            plot_layer_evolution(fd, p3)
        print()

    # ── 多帧总览 ───────────────────────────────────
    if cfg['save_overview'] and len(all_frames) > 1:
        overview_path = os.path.join(cfg['output_dir'], 'multi_frame_overview.png')
        plot_multi_frame_overview(all_frames, trajs, overview_path)

    print("\n完成！所有图已保存至:", cfg['output_dir'])
    print("=" * 55)


# ══════════════════════════════════════════════════════
# 命令行入口
# ══════════════════════════════════════════════════════
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='KAST-Net 注意力可视化（可选模块）')
    parser.add_argument('--enable',  action='store_true',
                        help='强制启用可视化（覆盖配置）')
    parser.add_argument('--disable', action='store_true',
                        help='强制禁用，直接退出')
    parser.add_argument('--scenario', type=int, default=None,
                        help='场景编号')
    parser.add_argument('--frames', type=int, nargs='+', default=None,
                        help='指定帧，如 --frames 5 15 25')
    parser.add_argument('--single', action='store_true',
                        help='模型是单向训练的（bidirectional=False）')
    args = parser.parse_args()

    cfg = dict(VIS_CFG)
    if args.enable:  cfg['enabled'] = True
    if args.disable: cfg['enabled'] = False
    if args.scenario is not None:  cfg['scenario_idx'] = args.scenario
    if args.frames is not None:    cfg['frames']       = args.frames
    if args.single:                cfg['bidirectional'] = False

    main(cfg)
