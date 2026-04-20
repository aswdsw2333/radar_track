# KAST-Net 代码审查报告

本文档记录在项目代码中发现的问题，按严重程度分为：
- 🔴 严重：影响结果正确性
- 🟡 警告：影响性能或边界情况
- 🔵 建议：代码质量问题

---

## TransformerDA.py

### 🔴 问题 1：`mean_meas` 被所有量测污染（含 padding 与杂波）
**位置**：`SinkhornMatcher.forward` 第 ~170 行
```python
mean_meas = measurements[:, :, :2].mean(dim=1, keepdim=True).expand(-1, N, -1)
```
**问题**：
- `measurements` 是 padding 到 `max_measurements=20` 的张量，无效位置填的是零
- 对所有 20 个位置取均值，零填充会把均值拉向 (0, 0)
- 例如 3 个真实量测在 (1000,1000) 附近，17 个零填充，均值变成 (150, 150)
- `pred_pos - mean_meas` 成为一个被 padding 数量污染的无意义向量

**修复**：应该用 `meas_mask` 做加权平均
```python
m_valid = meas_mask.float().unsqueeze(-1)   # [B, M, 1]
meas_xy = measurements[:, :, :2] * m_valid
mean_meas = meas_xy.sum(dim=1, keepdim=True) / (m_valid.sum(dim=1, keepdim=True) + 1e-6)
mean_meas = mean_meas.expand(-1, N, -1)
```

---

### 🟡 问题 2：Sinkhorn 迭代次数硬编码为 5
**位置**：`SinkhornMatcher.forward` Sinkhorn 循环
```python
for _ in range(5):
```
**问题**：
- 5 次迭代在 N=M=5 时勉强收敛，N=M=20 时远未收敛
- 训练时随机，推理时也随机，两者不一致
- SuperGlue 原文训练用 100 次

**修复**：做成可配置参数，训练时 5~10 次保证速度，推理时 30~50 次。

---

### 🟡 问题 3：`log_P` 初始化被 dustbin_score 污染到有效区域
**位置**：
```python
log_P = torch.zeros(B, N + 1, M + 1, device=scores.device) + self.dustbin_score
log_P[:, :N, :M] = scores
```
**问题**：
- 第一行初始化把整个矩阵（含 N×M 区域）填成 `dustbin_score`
- 第二行立刻覆盖 N×M 区域为 scores
- 逻辑没错，但 **dustbin_score 被同时用在第 N+1 行、第 N+1 列以及第 (N+1, M+1) 角**
- 论文里垃圾桶应该是两组独立参数：一组控制"轨迹→垃圾桶"倾向，一组控制"量测→垃圾桶"倾向

**建议**：分离为 `dustbin_track` 和 `dustbin_meas` 两个可学习参数，更符合 SuperGlue 原实现。

---

### 🔵 问题 4：数据流形不一致 — track 输入 18 维，meas 输入 4 维
**位置**：
```python
self.track_encoder = nn.Sequential(
    nn.Linear(history_len * state_dim + 2, d_model),  # 18 → 64
    ...
)
self.meas_encoder = nn.Sequential(
    nn.Linear(state_dim, d_model),  # 4 → 64
    ...
)
```
**问题**：
- 量测只有位置信息（另2维是 padding 的 0），轨迹有位置+速度+残差
- 两侧特征在 attention 里直接做内积，内容维度严重不对称
- 内积质量受限

**建议**：量测侧也构造时序特征，比如用 `[x, y, dx, dy, ‖z-pred‖]` 代替纯 `[x, y, 0, 0]`。



---

## Tracker.py

### 🔴 问题 5：阶段3所有未匹配量测都起始新轨迹，等同于每帧创造 ~20 条杂波轨迹
**位置**：`KalmanTracker.update` 第 ~180 行
```python
for j in range(len(measurements)):
    if j not in assigned_measurements:
        self._initialize_new_track(measurements[j])
```
**问题**：
- 在密集杂波场景下，每帧有 10+ 个未匹配量测（包含杂波）
- 每个都无条件起始 Tentative 轨迹
- 这些轨迹靠 `_handle_missing_detections` 里的 `missed_count < 2` 淘汰
- 但 Tentative 只要下一帧随便对上一个杂波就能"续命"
- 结果：跟踪器内部维护着大量幽灵轨迹，消耗 CPU 且污染后续阶段

**修复**：加一个距离门控，只有离现有轨迹远的量测才起始新轨迹。
```python
MIN_BIRTH_DIST = 30.0  # 新轨迹与已有轨迹的最小距离
for j in range(len(measurements)):
    if j in assigned_measurements: continue
    pos = measurements[j, :2]
    dists = [np.linalg.norm(t.state[:2] - pos) for t in self.tracks]
    if len(dists) == 0 or min(dists) > MIN_BIRTH_DIST:
        self._initialize_new_track(measurements[j])
```

---

### 🔴 问题 6：阶段2的距离门控写在 `compare_algorithms.py` 里但原版没有
**位置**：`Tracker.py` 阶段2
```python
dist_matrix = np.zeros((len(unmatched_tracks), len(unmatched_meas_indices)))
for i, track in enumerate(unmatched_tracks):
    for j, m_idx in enumerate(unmatched_meas_indices):
        dist_matrix[i, j] = np.linalg.norm(track.state[:2] - measurements[m_idx][:2])

row_ind, col_ind = linear_sum_assignment(dist_matrix)
for i, j in zip(row_ind, col_ind):
    if dist_matrix[i, j] < 50.0:
        ...
```
**问题**：
- 匈牙利算法必须找到匹配，即使代价极大
- 接着才用 `< 50.0` 过滤
- 当有 10 条未匹配轨迹 + 15 个杂波量测时，前 10 个距离都可能小于 50，却全是错配
- 缺少**全局最优前的门控**，匈牙利会给明显不合理的配对也分配

**修复**：门外的位置提前设为极大值。
```python
for i, track in enumerate(unmatched_tracks):
    for j, m_idx in enumerate(unmatched_meas_indices):
        d = np.linalg.norm(track.state[:2] - measurements[m_idx][:2])
        dist_matrix[i, j] = d if d < 50.0 else 1e9   # 门外直接设极大
```

---

### 🟡 问题 7：`Track.mark_missed` 把 `hits` 清零
**位置**：`Track.mark_missed`
```python
def mark_missed(self):
    self.missed_count += 1
    self.hits = 0           # ← 问题在这
    ...
```
**问题**：
- 每次漏检都清零 hits
- Tentative 轨迹只要中间漏检一次，`hits >= 3` 判断永远无法达成
- 用在 3/3 逻辑下不出问题（反正漏检一次就该死）
- 但如果改为 2/3 或 3/5 等 M/N 逻辑，`hits` 的语义完全失效

**修复**：删掉 `self.hits = 0`，改用 M/N 滑动窗口（你已在 `track_initiation.py` 里做对了）。

---

### 🟡 问题 8：`get_history` 返回的是状态列表，不是位置列表
**位置**：`_prepare_tracks_history`
```python
track_history = track.get_history(self.history_len)
flat_history = np.array(track_history).flatten()
```
**问题**：
- 历史是完整 4 维状态 [x, y, vx, vy]
- flatten 后成为 16 维 [x₁, y₁, vx₁, vy₁, x₂, y₂, vx₂, vy₂, ...]
- 网络拿到后无法区分哪个是位置、哪个是速度
- Linear 层必须自己学这个 "每4个一组" 的模式

**建议**：显式做时序编码，比如分别送 [位置序列, 速度序列] 两个分支。

---

### 🔵 问题 9：`score_threshold` 和距离门 80m 都是硬编码
**位置**：`KalmanTracker.__init__` 和 `update`
```python
def __init__(self, matcher, history_len=4, score_threshold=0.3, max_miss_count=5):
    ...
if np.linalg.norm(track.state[:2] - meas[:2]) > 80.0:   # 硬编码 80
```
**建议**：距离门也应该可配置，80m 对 `max_speed=5` 合理，换数据集就要改。



---

## main.py

### 🔴 问题 10：`__getitem__` 的 while 循环在边界情况会越界
**位置**：`MultiTargetTrackingDataset.__getitem__` 第 ~50 行
```python
def __getitem__(self, idx):
    scenario_idx = 0
    remaining_idx = idx
    while scenario_idx < len(self.scenarios):
        valid_steps = max(0, len(...) - self.history_len)
        if remaining_idx < valid_steps:
            t = remaining_idx + self.history_len
            break
        remaining_idx -= valid_steps
        scenario_idx += 1
    # ← 如果 while 循环自然结束（即 idx 超界），t 和 scenario_idx 都没定义
    scenario = self.scenarios[scenario_idx]    # IndexError
```
**问题**：
- 如果 `idx >= len(self)`，while 循环自然结束
- `scenario_idx = len(self.scenarios)`，下一行 `self.scenarios[scenario_idx]` 越界
- 正常 DataLoader 不会越界，但 `num_workers > 0` 或自定义 sampler 时可能出问题
- 这也是你之前遇到"卡住不动"的根本原因之一（while 内有懒加载引发的延迟）

**修复**：预计算 index_map，O(1) 查询（你已在 `test_matching_accuracy.py` 里做对了，但 `main.py` 仍是旧逻辑）。

---

### 🟡 问题 11：训练数据和测试数据的正负样本比例严重不平衡
**分析**：
- 每帧矩阵是 5×20 = 100 个位置
- 每帧真实匹配对最多 5 对（5 个目标各对 1 个量测）
- **正负比 ≈ 5:95**
- NLL 损失对所有位置平等加权，梯度被负样本主导
- AP 看起来还行但阈值学不好，导致 precision 虚高 recall 偏低

**修复**：
```python
# 加权 NLL
pos_weight = (valid_matrix.sum() - target.sum()) / (target.sum() + 1e-6)  # 约19
weighted_target = target + target * (pos_weight - 1)  # 正样本加权
loss = -torch.sum(weighted_target * torch.log(pred_P) * valid_matrix) / (valid_matrix.sum() + 1e-6)
```
或者直接用 Focal Loss。

---

### 🟡 问题 12：验证集用于保存最佳模型，但 AP 不能反映跟踪性能
**位置**：`train_model` 函数
```python
if val_metrics['ap'] > best_ap:
    best_ap = val_metrics['ap']
    matcher.save_model(...)
```
**问题**：
- AP 是"匹配精度"指标，和"跟踪性能"（OSPA、MOTA）有差异
- AP 最高的模型在 OSPA 上未必最好
- 尤其当 Sinkhorn 输出比较尖锐时，AP 会很高但实际决策能力可能没提升

**建议**：每个 epoch 额外跑 3~5 个场景的 OSPA 作为次要指标参考。


---

## utils.py

### 🟡 问题 13：`track_scenario` 里有大量 print 语句拖慢测试速度
**位置**：`track_scenario` 每个时间步打印 5~10 行
**影响**：
- 终端 I/O 成为瓶颈，评估 10 场景 × 50 帧要刷屏几千行
- 你已用 `suppress_stdout()` 在 `test_matching_accuracy.py` 和 `compare_algorithms.py` 里屏蔽
- 但 `utils.py` 本身应该提供 `verbose` 参数

**修复**：
```python
def track_scenario(tracker, true_trajectories, measurements, history_len, verbose=False):
    ...
    if verbose:
        print(...)
```

---

### 🔴 问题 14：`calculate_tracking_metrics` 的 ID 切换统计有 bug
**位置**：`utils.py` 第 ~160 行附近
```python
for gt_idx, track_id, _ in matched_pairs:
    current_assignments[gt_idx] = track_id
    if gt_idx in gt_id_assignments:
        prev_track_id = gt_id_assignments[gt_idx]
        if track_id != prev_track_id:
            metrics['id_switches'] += 1
    gt_id_assignments[gt_idx] = track_id
```
**问题**：
- `gt_id_assignments` 是全局累积的字典，只要某帧 gt_idx 对应的 track_id 换了就计一次 IDS
- 但如果 gt_idx 在某帧漏检，下一帧又被新 track_id 接上，这其实是"轨迹碎片"而非 ID 切换
- 当前代码会把碎片也计入 IDS，数值虚高

**修复**：只有当前帧和上一帧都有匹配，且 track_id 不同，才算 IDS。
```python
if gt_idx in gt_id_assignments and gt_idx in last_frame_assignments:
    if gt_id_assignments[gt_idx] != track_id:
        metrics['id_switches'] += 1
```

---

## ospa_distance.py

### 🟡 问题 15：OSPA 在 `m==n==0` 时返回 0，但其他空集情况返回 c
**位置**：`ospa_distance` 函数开头
```python
if m == 0 and n == 0:
    return 0.0, 0.0, 0.0
if m == 0:
    return c, 0.0, c
if n == 0:
    return c, 0.0, c
```
**问题**：
- 这个逻辑其实是对的（空对空距离为0，空对非空距离为c）
- 但当场景中某帧真实目标和估计目标都为 0 时，OSPA 为 0 会拉低整体均值
- 在评估时应该排除"双空"帧，或者明确标注它们

**建议**：在评估函数里加选项 `skip_empty_frames=True`，默认跳过双空帧。

---

### 🔵 问题 16：OSPA 计算用 Python 循环构造代价矩阵，慢
**位置**：
```python
for i in range(m):
    for j in range(n):
        dist = np.sqrt(np.sum((X[i][:2] - Y[j][:2]) ** 2))
        cost_matrix[i, j] = min(dist, c) ** p
```
**建议**：向量化
```python
diff = X[:, None, :2] - Y[None, :, :2]
dist = np.sqrt((diff ** 2).sum(axis=-1))
cost_matrix = np.minimum(dist, c) ** p
```
性能提升约 50~100 倍，50帧×10场景的评估会从分钟级降到秒级。

---

## NonlinearDataGenerator.py

### 🟡 问题 17：CT模型在 ω 非常小时数值不稳定
**位置**：`_ct_step`
```python
if abs(omega) < 1e-6:
    return np.array([x + vx*dt, y + vy*dt, vx, vy])
```
**问题**：
- 阈值 1e-6 对应 5.7e-5 deg/帧，几乎不会触发
- 实际当 omega ≈ 1e-4 时，`sin(omega)/omega` 和 `(1-cos(omega))/omega` 都会有严重数值误差
- 建议提高阈值到 1e-4

---

### 🟡 问题 18：簇状杂波中心走出区域没有反弹机制
**位置**：`_generate_measurements`
```python
clust_centers += np.random.normal(0, 1.0, clust_centers.shape)
clust_centers = np.clip(clust_centers, [100, 100], [self.area[0]-100, self.area[1]-100])
```
**问题**：
- 用 `clip` 强行限制在边界内
- 当簇中心撞到边界时会"粘"在上面，产生连续几帧同一位置的密集杂波
- 真实地物反射不会这样

**修复**：用反弹逻辑
```python
for k in range(len(clust_centers)):
    for d in range(2):
        if clust_centers[k, d] < 100: clust_centers[k, d] = 200 - clust_centers[k, d]
        if clust_centers[k, d] > self.area[d]-100:
            clust_centers[k, d] = 2*(self.area[d]-100) - clust_centers[k, d]
```

---

## track_initiation.py

### 🟡 问题 19：`_init_track` 的速度门控实际没起作用
**位置**：`KalmanTrackerWithInitiation._init_track`
```python
for t in self.tracks:
    if t.state_type == 'Tentative' and t.age >= 1:
        prev_pos = t.state[:2]
        if not self.gate.velocity_gate(prev_pos, new_pos):
            pass  # ← 仍然起始新轨迹，由 M/N 窗口自然淘汰
```
**问题**：
- 写了速度门控但 `pass` 意味着什么都不做
- 实际仍然无条件起始新轨迹
- 速度门形同虚设

**修复**：明确记录速度门的统计，或真正拒绝起始
```python
# 选项A：记录但放行（当前）
self._velocity_gate_rejects += 1

# 选项B：真正拒绝
rejected = False
for t in self.tracks:
    if t.state_type == 'Tentative' and t.age >= 1:
        if not self.gate.velocity_gate(t.state[:2], new_pos):
            rejected = True; break
if not rejected:
    # 才起始新轨迹
```

---

### 🔵 问题 20：`MNCounter` 初始化后立即 `hit()`，首帧命中被计两次
**位置**：`TrackWithInitiation.__init__`
```python
self.mn = MNCounter(M, N)
self.mn.hit()   # 第一帧算一次命中
```
**后续 `update` 里又调用 `super().update(kf, measurement)` → `self.hits += 1`**
**问题**：
- 新轨迹创建时 hit 计数器+1
- 下一帧 `update` 时 hit 计数器又 +1
- 实际应该只算一次

**建议**：初始化时不 hit，让首次 update 自然触发。

