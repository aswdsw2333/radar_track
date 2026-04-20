"""
NonlinearDataGenerator.py
=========================
非线性运动场景数据生成器，与现有框架完全兼容。

新增场景类型：
  ct_turn   — 协调转弯（Coordinated Turn, CT模型），角速度恒定
  s_shape   — S型机动，正负角速度交替，模拟规避动作
  mixed     — 混合场景：CT转弯目标 + 交叉直线目标

新增杂波类型：
  簇状杂波  — 1~3个杂波簇，每簇内量测密集，模拟地物/干扰源反射

数据格式与 DenseCrossingMultiTargetTrackingDataGenerator 完全一致：
  true_trajectories, measurements, association_matrices
  可直接送入 main.py 的 MultiTargetTrackingDataset

运行：
  python NonlinearDataGenerator.py
"""

import numpy as np
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
from pylab import mpl

mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei']
mpl.rcParams['axes.unicode_minus'] = False


class NonlinearMTTDataGenerator:
    """
    非线性多目标跟踪数据生成器

    参数（与原生成器对齐）
    ----------------------
    num_scenarios          : 场景总数
    num_targets            : 每场景目标数
    scenario_length        : 每场景帧数
    area_size              : 监视区域 (m×m)
    max_speed              : 最大速度 (m/帧)
    position_noise_std     : 过程噪声标准差 (m)
    measurement_noise_std  : 量测噪声标准差 (m)
    detection_probability  : 检测概率
    false_alarm_rate       : 每帧虚假量测数 / 目标数
    max_measurements       : 每帧最大量测数
    n_clutter_clusters     : 每帧簇状杂波团数 (0=关闭)
    cluster_radius         : 杂波簇半径 (m)
    cluster_intensity      : 每簇平均量测数
    seed                   : 随机种子
    """

    def __init__(self,
                 num_scenarios=300,
                 num_targets=5,
                 scenario_length=100,
                 area_size=(2000, 2000),
                 max_speed=5.0,
                 position_noise_std=2.0,
                 measurement_noise_std=10.0,
                 detection_probability=0.92,
                 false_alarm_rate=0.3,
                 max_measurements=20,
                 n_clutter_clusters=2,
                 cluster_radius=80.0,
                 cluster_intensity=3,
                 seed=2025):

        self.N        = num_scenarios
        self.T        = num_targets
        self.L        = scenario_length
        self.area     = area_size
        self.vmax     = max_speed
        self.pn_std   = position_noise_std
        self.mn_std   = measurement_noise_std
        self.Pd       = detection_probability
        self.far      = false_alarm_rate
        self.Mmax     = max_measurements
        self.n_clust  = n_clutter_clusters
        self.c_radius = cluster_radius
        self.c_intens = cluster_intensity
        np.random.seed(seed)

    # ──────────────────────────────────────────────────
    # CT 模型状态转移（核心）
    # ──────────────────────────────────────────────────
    @staticmethod
    def _ct_step(state: np.ndarray, omega: float, dt: float = 1.0) -> np.ndarray:
        """
        协调转弯一步传播。
        state: [x, y, vx, vy]
        omega: 转弯角速度 (rad/帧)，正=左转，负=右转
        """
        x, y, vx, vy = state
        if abs(omega) < 1e-6:          # 近似直线
            return np.array([x + vx*dt, y + vy*dt, vx, vy])
        s = np.sin(omega * dt)
        c = np.cos(omega * dt)
        xn  = x  + s/omega * vx - (1-c)/omega * vy
        yn  = y  + (1-c)/omega * vx + s/omega * vy
        vxn = c * vx - s * vy
        vyn = s * vx + c * vy
        return np.array([xn, yn, vxn, vyn])

    def _is_inside(self, state: np.ndarray, margin: float = 0.0) -> bool:
        """
        判断目标状态是否仍在场景边界内。
        margin=0 表示只要还在 [0, area] 之内就算合法。
        """
        ax, ay = self.area
        x, y = state[0], state[1]
        return (margin <= x <= ax - margin) and (margin <= y <= ay - margin)

    def _random_start(self, padding=200.0):
        """
        非线性场景专用起始：从场景内部随机位置出发，速度方向完全随机。
        ★ 修改：不再强制从边缘出发
                - 边缘起始 + CT 弯曲 = 目标绕回边缘，全堆在角落
                - 内部起始 + CT 弯曲 = 目标在场景中央画出优美的弧线
        """
        ax, ay = self.area
        # 在距边缘 padding 的内部区域随机取起始位置
        px = np.random.uniform(padding, ax - padding)
        py = np.random.uniform(padding, ay - padding)
        pos = np.array([px, py])

        # 速度方向完全随机（360°）
        angle = np.random.uniform(0, 2 * np.pi)
        vel_dir = np.array([np.cos(angle), np.sin(angle)])
        speed = np.random.uniform(self.vmax * 0.75, self.vmax)
        return np.concatenate([pos, vel_dir * speed])

    # ──────────────────────────────────────────────────
    # 轨迹生成：协调转弯（CT）
    # ──────────────────────────────────────────────────
    def _gen_ct_trajectory(self):
        """
        全程使用单一角速度的协调转弯。
        ★ 修改：降低 ω 到 1~2.5 deg/帧，增大转弯半径
                假设 v=12 m/帧，ω=2 deg/帧 → R = v/ω ≈ 344 m
                100 帧走过的弧长约 1200 m，在 2000×2000 场景里可见一条明显弯曲的大弧
        """
        state = self._random_start()
        omega_deg = np.random.uniform(1.0, 2.5)            # ★ 1.0~2.5 deg/帧
        omega = np.deg2rad(omega_deg) * np.random.choice([-1, 1])

        traj = np.zeros((self.L, 4))
        traj[0] = state
        alive = True    # ★ 目标是否仍在场景内
        for t in range(1, self.L):
            if not alive:
                # 目标已出界，后续帧保持静止（位置=上一帧，速度=0）
                traj[t] = np.array([traj[t-1, 0], traj[t-1, 1], 0.0, 0.0])
                continue
            noise = np.array([
                np.random.normal(0, self.pn_std),
                np.random.normal(0, self.pn_std),
                np.random.normal(0, self.pn_std * 0.05),
                np.random.normal(0, self.pn_std * 0.05),
            ])
            new_state = self._ct_step(traj[t-1], omega) + noise
            if not self._is_inside(new_state):
                # 出界直接截断，后续帧全部保持在上一帧位置
                alive = False
                traj[t] = np.array([traj[t-1, 0], traj[t-1, 1], 0.0, 0.0])
            else:
                traj[t] = new_state
        return traj

    # ──────────────────────────────────────────────────
    # 轨迹生成：S型机动
    # ──────────────────────────────────────────────────
    def _gen_sshape_trajectory(self):
        """
        S型机动：正/负角速度交替，每段持续 seg_len 帧。
        ★ 修改：真正的 S 型要求 "直行 → 缓转 → 直行 → 反向缓转"
                - omega_base: 2.5~4 deg/帧 (原 4~7 偏大)
                - seg_len:    25~40 帧 (原 15~25 偏短，一段转不完就切换)
                - 经过参数调优，使一段弧形跨度 ≈ 500m，3 段 S 型总长 ≈ 1500m
        """
        state = self._random_start()
        omega_base = np.deg2rad(np.random.uniform(2.5, 4.0))   # ★ 降低
        seg_len    = np.random.randint(25, 41)                 # ★ 加长
        sign       = np.random.choice([-1, 1])

        traj = np.zeros((self.L, 4))
        traj[0] = state
        alive = True
        for t in range(1, self.L):
            if not alive:
                traj[t] = np.array([traj[t-1, 0], traj[t-1, 1], 0.0, 0.0])
                continue
            seg_idx = t // seg_len
            omega = omega_base * sign * ((-1) ** seg_idx)      # 每段翻转方向
            noise = np.array([
                np.random.normal(0, self.pn_std),
                np.random.normal(0, self.pn_std),
                np.random.normal(0, self.pn_std * 0.05),
                np.random.normal(0, self.pn_std * 0.05),
            ])
            new_state = self._ct_step(traj[t-1], omega) + noise
            if not self._is_inside(new_state):
                alive = False
                traj[t] = np.array([traj[t-1, 0], traj[t-1, 1], 0.0, 0.0])
            else:
                traj[t] = new_state
        return traj

    # ──────────────────────────────────────────────────
    # 直线轨迹（复用，用于混合场景中的交叉目标）
    # ──────────────────────────────────────────────────
    def _gen_linear_trajectory(self):
        state = self._random_start()
        A = np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]], dtype=float)
        traj = np.zeros((self.L, 4))
        traj[0] = state
        alive = True
        for t in range(1, self.L):
            if not alive:
                traj[t] = np.array([traj[t-1, 0], traj[t-1, 1], 0.0, 0.0])
                continue
            noise = np.array([np.random.normal(0, self.pn_std),
                              np.random.normal(0, self.pn_std),
                              np.random.normal(0, self.pn_std*0.05),
                              np.random.normal(0, self.pn_std*0.05)])
            new_state = A @ traj[t-1] + noise
            if not self._is_inside(new_state):
                alive = False
                traj[t] = np.array([traj[t-1, 0], traj[t-1, 1], 0.0, 0.0])
            else:
                traj[t] = new_state
        return traj

    # ──────────────────────────────────────────────────
    # 簇状杂波生成（关键新功能）
    # ──────────────────────────────────────────────────
    def _gen_cluster_clutter(self, t: int,
                              cluster_centers: np.ndarray) -> np.ndarray:
        """
        在给定杂波簇中心附近，按泊松过程生成量测点。
        cluster_centers: [n_clust, 2] — 本帧的簇中心位置
        返回: [N_false, 4] 的量测数组（z、vx、vy 全0）
        """
        clutter_list = []
        for cx, cy in cluster_centers:
            n_pts = np.random.poisson(self.c_intens)   # 泊松随机数量
            for _ in range(n_pts):
                angle = np.random.uniform(0, 2*np.pi)
                r     = self.c_radius * np.sqrt(np.random.uniform(0, 1))
                x = cx + r * np.cos(angle) + np.random.normal(0, self.mn_std*0.5)
                y = cy + r * np.sin(angle) + np.random.normal(0, self.mn_std*0.5)
                # 剔除超出区域的点
                if 0 <= x <= self.area[0] and 0 <= y <= self.area[1]:
                    clutter_list.append([x, y, 0.0, 0.0])
        return np.array(clutter_list) if clutter_list else np.zeros((0, 4))

    # ──────────────────────────────────────────────────
    # 量测生成（含簇状杂波）
    # ──────────────────────────────────────────────────
    def _generate_measurements(self, true_trajs: list) -> tuple:
        """
        生成整个场景的量测序列。

        簇状杂波设计：
          - 每个场景随机生成 n_clust 个杂波簇中心（固定位置）
          - 每帧该簇以泊松强度 cluster_intensity 产生随机量测
          - 簇中心做慢速随机游走（模拟地物缓慢漂移），速度 ~1 m/帧
        """
        # 本场景的杂波簇中心（随机游走初始位置）
        clust_centers = np.array([
            [np.random.uniform(200, self.area[0]-200),
             np.random.uniform(200, self.area[1]-200)]
            for _ in range(self.n_clust)
        ]) if self.n_clust > 0 else np.zeros((0, 2))

        measurements, labels, det_pattern = [], [], []
        n_tgt = len(true_trajs)
        dp = np.random.rand(self.L, n_tgt) < self.Pd

        # ★ 对每个目标，找出它"出界时刻"——即速度变为 0 的首帧
        # 出界后不再生成量测（等同于目标飞出雷达视野）
        alive_until = []
        for tr in true_trajs:
            tr = np.asarray(tr, dtype=float)
            last_alive = self.L  # 默认全程都在
            for t in range(1, self.L):
                if abs(tr[t, 2]) < 1e-6 and abs(tr[t, 3]) < 1e-6:
                    last_alive = t
                    break
            alive_until.append(last_alive)

        for t in range(self.L):
            meas_t, lab_t = [], []

            # 真实目标量测
            for i in range(n_tgt):
                if t >= alive_until[i]:    # ★ 目标已出界，不产生量测
                    continue
                if dp[t, i]:
                    pos = true_trajs[i][t, :2]
                    z   = pos + np.random.normal(0, self.mn_std, 2)
                    meas_t.append([z[0], z[1], 0.0, 0.0])
                    lab_t.append(1)

            # 均匀随机杂波
            n_fa = int(np.round(n_tgt * self.far))
            for _ in range(n_fa):
                x = np.random.uniform(0, self.area[0])
                y = np.random.uniform(0, self.area[1])
                meas_t.append([x, y, 0.0, 0.0])
                lab_t.append(0)

            # 簇状杂波
            if self.n_clust > 0:
                clutter = self._gen_cluster_clutter(t, clust_centers)
                for row in clutter:
                    meas_t.append(row.tolist())
                    lab_t.append(0)
                # 簇中心慢速随机游走
                clust_centers += np.random.normal(0, 1.0, clust_centers.shape)
                clust_centers = np.clip(clust_centers,
                                        [100, 100],
                                        [self.area[0]-100, self.area[1]-100])

            # 截断至 max_measurements
            if len(meas_t) > self.Mmax:
                real_idx  = [k for k,l in enumerate(lab_t) if l==1]
                false_idx = [k for k,l in enumerate(lab_t) if l==0]
                keep = list(real_idx)
                rem  = self.Mmax - len(keep)
                if rem > 0 and false_idx:
                    keep += list(np.random.choice(false_idx,
                                                  min(rem, len(false_idx)),
                                                  replace=False))
                meas_t = [meas_t[k] for k in keep]
                lab_t  = [lab_t[k]  for k in keep]

            meas_arr = np.array(meas_t) if meas_t else np.zeros((0, 4))
            measurements.append(meas_arr)
            labels.append(np.array(lab_t, dtype=int))
            det_pattern.append(dp[t])

        return measurements, labels, dp

    # ──────────────────────────────────────────────────
    # 关联矩阵生成（与原生成器逻辑一致）
    # ──────────────────────────────────────────────────
    def _generate_assoc(self, true_trajs: list,
                         measurements: list,
                         det_pattern: np.ndarray) -> list:
        assoc_all = []
        n_tgt = len(true_trajs)

        # ★ 确定每个目标的存活帧数（与 _generate_measurements 同逻辑）
        alive_until = []
        for tr in true_trajs:
            tr = np.asarray(tr, dtype=float)     # ★ 强转 float，避免 object dtype 报错
            last_alive = self.L
            for t in range(1, self.L):
                if abs(tr[t, 2]) < 1e-6 and abs(tr[t, 3]) < 1e-6:
                    last_alive = t
                    break
            alive_until.append(last_alive)

        for t in range(self.L):
            mat = np.zeros((n_tgt, self.Mmax))
            meas_t = measurements[t]
            if len(meas_t) == 0:
                assoc_all.append(mat)
                continue
            for i in range(n_tgt):
                if t >= alive_until[i]:        # ★ 目标已出界，跳过
                    continue
                if not det_pattern[t, i]:
                    continue
                tgt_pos = true_trajs[i][t, :2]
                dists   = np.linalg.norm(meas_t[:, :2] - tgt_pos, axis=1)
                j_min   = int(np.argmin(dists))
                if dists[j_min] < 50.0 and j_min < self.Mmax:
                    mat[i, j_min] = 1.0
            assoc_all.append(mat)
        return assoc_all

    # ──────────────────────────────────────────────────
    # 场景类型分配
    # ──────────────────────────────────────────────────
    SCENE_DIST = {
        'ct_turn' : 0.35,   # 协调转弯
        's_shape' : 0.35,   # S型机动
        'mixed'   : 0.30,   # 混合（CT + 直线交叉）
    }

    def _pick_trajectory(self, scene_type: str) -> np.ndarray:
        if scene_type == 'ct_turn':
            return self._gen_ct_trajectory()
        elif scene_type == 's_shape':
            return self._gen_sshape_trajectory()
        else:  # mixed：随机选CT或直线
            if np.random.rand() < 0.5:
                return self._gen_ct_trajectory()
            else:
                return self._gen_linear_trajectory()

    # ──────────────────────────────────────────────────
    # 主生成函数
    # ──────────────────────────────────────────────────
    def generate_dataset(self) -> dict:
        """生成完整数据集，返回与原生成器相同格式的字典"""
        # 按比例分配场景类型
        counts = {}
        total  = 0
        for st, p in self.SCENE_DIST.items():
            counts[st] = int(self.N * p)
            total += counts[st]
        if total < self.N:
            counts['mixed'] += self.N - total

        true_trajs_all, meas_all, assoc_all, labels_all = [], [], [], []

        for scene_type, cnt in counts.items():
            for _ in tqdm(range(cnt), desc=f"  生成 {scene_type}"):
                trajs = [self._pick_trajectory(scene_type)
                         for _ in range(self.T)]
                meas, labs, dp = self._generate_measurements(trajs)
                assoc = self._generate_assoc(trajs, meas, dp)

                true_trajs_all.append(trajs)
                meas_all.append(meas)
                assoc_all.append(assoc)
                labels_all.append(labs)

        return {
            'true_trajectories':  np.array(true_trajs_all, dtype=object),
            'measurements':       np.array(meas_all,       dtype=object),
            'association_matrices': np.array(assoc_all,    dtype=object),
            'labels':             np.array(labels_all,     dtype=object),
        }

    # ──────────────────────────────────────────────────
    # 分割并保存
    # ──────────────────────────────────────────────────
    def split_and_save(self, data: dict, save_dir: str,
                       ratios=(0.7, 0.15, 0.15)) -> None:
        os.makedirs(save_dir, exist_ok=True)
        N = len(data['true_trajectories'])
        idx = np.random.permutation(N)
        n_tr = int(N * ratios[0])
        n_va = int(N * ratios[1])

        splits = {
            'nonlinear_train': idx[:n_tr],
            'nonlinear_val':   idx[n_tr:n_tr+n_va],
            'nonlinear_test':  idx[n_tr+n_va:],
        }
        for name, sel in splits.items():
            subset = {k: v[sel] for k, v in data.items()}
            path = os.path.join(save_dir, f'{name}.npz')
            np.savez_compressed(path, **subset)
            print(f"  已保存 {path}  ({len(sel)} 个场景)")

    # ──────────────────────────────────────────────────
    # 可视化（抽查用）
    # ──────────────────────────────────────────────────
    def visualize(self, data: dict, save_dir: str, n_show: int = 4) -> None:
        os.makedirs(save_dir, exist_ok=True)
        for sc_idx in range(min(n_show, len(data['true_trajectories']))):
            trajs = data['true_trajectories'][sc_idx]
            meas  = data['measurements'][sc_idx]

            fig, ax = plt.subplots(figsize=(8, 8))
            colors = plt.cm.tab10(np.linspace(0, 1, len(trajs)))

            for i, traj in enumerate(trajs):
                traj = np.asarray(traj, dtype=float)      # ★ 强转 float，避免 object 类型报错
                alive_end = self.L
                for t in range(1, self.L):
                    if abs(traj[t, 2]) < 1e-6 and abs(traj[t, 3]) < 1e-6:
                        alive_end = t
                        break
                live_traj = traj[:alive_end]
                if len(live_traj) < 2:
                    continue

                ax.plot(live_traj[:, 0], live_traj[:, 1],
                        '-', color=colors[i], lw=2.0, alpha=0.9,
                        label=f'目标{i+1}')
                ax.scatter(live_traj[0, 0], live_traj[0, 1],
                           marker='o', color=colors[i], s=60, zorder=5)
                ax.scatter(live_traj[-1, 0], live_traj[-1, 1],
                           marker='s', color=colors[i], s=60, zorder=5)

            for t in range(0, self.L, 2):        # ★ 每2帧画一次量测（原5帧，杂波更清晰）
                if len(meas[t]) > 0:
                    ax.scatter(meas[t][:, 0], meas[t][:, 1],
                               c='gray', alpha=0.25, s=10, marker='x')

            ax.set_xlim(0, self.area[0])
            ax.set_ylim(0, self.area[1])
            ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
            ax.set_title(f'场景 {sc_idx}（每5帧量测）')
            ax.legend(loc='upper right', fontsize=9)
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            out = os.path.join(save_dir, f'scenario_{sc_idx}.png')
            plt.savefig(out, dpi=130)
            plt.close()
            print(f'  可视化已保存 → {out}')


# ══════════════════════════════════════════════════════
# 入口
# ══════════════════════════════════════════════════════
if __name__ == '__main__':
    print('=' * 58)
    print('  非线性场景数据集生成器')
    print('  场景：CT转弯 / S型机动 / 混合')
    print('  杂波：均匀随机 ')
    print('=' * 58)

    SAVE_DIR  = 'nonlinear_datasets'
    VIS_DIR   = 'nonlinear_datasets/visualizations'

    gen = NonlinearMTTDataGenerator(
        num_scenarios         = 300,
        num_targets           = 5,
        scenario_length       = 100,
        area_size             = (2000, 2000),
        max_speed             = 12.0,
        position_noise_std    = 2.0,
        measurement_noise_std = 10.0,
        detection_probability = 0.95,  # ★ 0.92→0.95，减少漏检
        false_alarm_rate      = 0.8,   # ★ 1.5→0.8，每帧约 4 个均匀杂波（适中）
        max_measurements      = 20,
        n_clutter_clusters    = 0,     # ★ 关闭簇状杂波（原来 2）
        cluster_radius        = 100.0,
        cluster_intensity     = 5,
        seed                  = 2025,
    )

    print('\n[1/3] 生成数据集...')
    data = gen.generate_dataset()

    print('\n[2/3] 分割并保存...')
    gen.split_and_save(data, SAVE_DIR)

    print('\n[3/3] 可视化抽查...')
    gen.visualize(data, VIS_DIR, n_show=4)

    print('\n完成！数据集保存在:', SAVE_DIR)
    print('  nonlinear_train.npz / nonlinear_val.npz / nonlinear_test.npz')
    print('=' * 58)

    # ── 打印数据集统计 ──────────────────────────────
    import os
    train = np.load(os.path.join(SAVE_DIR, 'nonlinear_train.npz'),
                    allow_pickle=True)
    meas_sample = train['measurements'][0]
    n_frames    = len(meas_sample)
    avg_meas    = np.mean([len(meas_sample[t]) for t in range(n_frames)])
    real_meas   = train['labels'][0]
    avg_real    = np.mean([int(real_meas[t].sum()) for t in range(n_frames)])

    print(f'\n  训练集统计（第0场景）:')
    print(f'  帧数={n_frames}  平均总量测={avg_meas:.1f}  '
          f'平均真实量测={avg_real:.1f}  '
          f'平均杂波={avg_meas-avg_real:.1f}')
