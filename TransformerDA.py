import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from gru_encoder import GRUTrackEncoder   # ★ 新增 GRU 编码器
from Tracker import KalmanTracker
from utils import calculate_tracking_metrics, track_scenario


class AttentionalGNNLayer(nn.Module):
    """
    轻量级交替注意力层（升级为双向交叉注意力）

    改进点：
    - 原版：仅轨迹查询量测（track_feat 被更新），量测侧被忽略
    - 新版：增加量测查询轨迹（meas_feat 也被更新），两侧信息充分交互
    - 可通过 bidirectional=False 退化为原版行为，便于消融对比

    新增功能：
    - return_attn=True 时返回每层的注意力权重，用于可视化
    """

    def __init__(self, d_model=64, nhead=4, dropout=0.1, bidirectional=True):
        super().__init__()
        self.bidirectional = bidirectional

        # 两侧自注意力
        self.track_self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.meas_self_attn  = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)

        # 交叉注意力：轨迹 → 量测（原有）
        self.cross_t2m = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        # 交叉注意力：量测 → 轨迹（新增，用于双向）
        if bidirectional:
            self.cross_m2t = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
            self.norm_m2t  = nn.LayerNorm(d_model)

        # LayerNorm
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        # FFN (轨迹侧)
        self.mlp_track = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model)
        )
        self.norm4 = nn.LayerNorm(d_model)

        # FFN (量测侧，双向时新增)
        if bidirectional:
            self.mlp_meas = nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.GELU(),
                nn.Linear(d_model * 2, d_model)
            )
            self.norm5 = nn.LayerNorm(d_model)

    def forward(self, track_feat, meas_feat, track_mask=None, meas_mask=None,
                return_attn=False):
        """
        参数
        ----
        return_attn : 若 True，返回 (track_feat, meas_feat, attn_dict)
                      attn_dict 含 'track_self', 'meas_self', 't2m', 'm2t' 四种权重
        """
        attn_dict = {} if return_attn else None

        # 1. 轨迹自注意力
        track_pad_mask = ~track_mask if track_mask is not None else None
        attn_t, w_ts = self.track_self_attn(track_feat, track_feat, track_feat,
                                             key_padding_mask=track_pad_mask,
                                             need_weights=return_attn)
        track_feat = self.norm1(track_feat + attn_t)
        if return_attn: attn_dict['track_self'] = w_ts

        # 2. 量测自注意力
        meas_pad_mask = ~meas_mask if meas_mask is not None else None
        attn_m, w_ms = self.meas_self_attn(meas_feat, meas_feat, meas_feat,
                                            key_padding_mask=meas_pad_mask,
                                            need_weights=return_attn)
        meas_feat = self.norm2(meas_feat + attn_m)
        if return_attn: attn_dict['meas_self'] = w_ms

        # 3a. 交叉注意力：轨迹查询量测（track_feat 被更新）
        attn_cross_t, w_t2m = self.cross_t2m(track_feat, meas_feat, meas_feat,
                                              key_padding_mask=meas_pad_mask,
                                              need_weights=return_attn)
        track_feat_new = self.norm3(track_feat + attn_cross_t)
        if return_attn: attn_dict['t2m'] = w_t2m

        # 3b. 双向：量测查询轨迹（meas_feat 被更新）★ 新增
        if self.bidirectional:
            attn_cross_m, w_m2t = self.cross_m2t(meas_feat, track_feat, track_feat,
                                                  key_padding_mask=track_pad_mask,
                                                  need_weights=return_attn)
            meas_feat = self.norm_m2t(meas_feat + attn_cross_m)
            if return_attn: attn_dict['m2t'] = w_m2t

        track_feat = track_feat_new

        # 4a. 轨迹侧 FFN
        track_feat = self.norm4(track_feat + self.mlp_track(track_feat))

        # 4b. 量测侧 FFN（双向时）
        if self.bidirectional:
            meas_feat = self.norm5(meas_feat + self.mlp_meas(meas_feat))

        if return_attn:
            return track_feat, meas_feat, attn_dict
        return track_feat, meas_feat


class SinkhornMatcher(nn.Module):
    """基于最优传输的匹配核心"""

    def __init__(self, state_dim=4, history_len=4, d_model=64, n_layers=2,
                 bidirectional=True, use_gru=True):
        super().__init__()
        self.history_len   = history_len
        self.d_model       = d_model
        self.bidirectional = bidirectional
        self.use_gru       = use_gru       # ★ GRU 开关
        self.state_dim     = state_dim

        # 特征提取器：两种选择
        if use_gru:
            # ★ GRU 时序编码（新）
            self.track_encoder = GRUTrackEncoder(
                state_dim=state_dim,
                history_len=history_len,
                d_model=d_model,
                n_layers=1,
                use_bidir=False,
            )
        else:
            # 原版 Linear 编码（保留用于消融对比）
            self.track_encoder = nn.Sequential(
                nn.Linear(history_len * state_dim + 2, d_model * 2),
                nn.GELU(),
                nn.Linear(d_model * 2, d_model),
                nn.LayerNorm(d_model)
            )

        self.meas_encoder = nn.Sequential(
            nn.Linear(state_dim, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model)
        )

        # 交替注意力层（带双向开关）
        self.layers = nn.ModuleList([
            AttentionalGNNLayer(d_model, bidirectional=bidirectional)
            for _ in range(n_layers)
        ])

        # 匹配评分缩放因子和可学习的“垃圾桶”分数
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.dustbin_score = nn.Parameter(torch.tensor(0.0))

    def forward(self, tracks_history, measurements, track_mask=None, meas_mask=None,
                return_attn=False):
        """
        参数
        ----
        return_attn : 若 True，返回 (prob_matrix, attn_info)
                      attn_info 含每层的注意力权重 + 最终得分矩阵 + 概率矩阵（未含垃圾桶）
        """
        B, N, _ = tracks_history.shape
        _, M, _ = measurements.shape

        if track_mask is None: track_mask = torch.ones(B, N, dtype=torch.bool, device=tracks_history.device)
        if meas_mask is None: meas_mask = torch.ones(B, M, dtype=torch.bool, device=tracks_history.device)

        # === 1. 显式计算KF预测与残差 (非常关键！) ===
        # 获取最新一帧的状态作为当前状态 (state_dim = 4: x, y, vx, vy)
        last_states = tracks_history.view(B, N, self.history_len, -1)[:, :, -1, :]
        # 预测下一帧位置: x_pred = x + vx * dt (假设dt=1.0)
        pred_pos = last_states[:, :, :2] + last_states[:, :, 2:4]

        # 计算全局上下文特征 (用 meas_mask 加权平均，排除 padding 污染)  ★ 修复
        m_valid   = meas_mask.float().unsqueeze(-1)                   # [B, M, 1]
        meas_xy   = measurements[:, :, :2] * m_valid
        mean_meas = meas_xy.sum(dim=1, keepdim=True) / \
                    (m_valid.sum(dim=1, keepdim=True) + 1e-6)         # [B, 1, 2]
        mean_meas = mean_meas.expand(-1, N, -1)
        # 将相对预测偏差加入轨迹特征
        relative_pos = pred_pos - mean_meas

        # === 2. 特征编码 ===
        # ★ 根据 use_gru 开关选择编码方式
        if self.use_gru:
            # GRU 编码器接收原始 history + 残差两个独立输入
            track_feat = self.track_encoder(tracks_history, relative_pos)
        else:
            # 原版 Linear 编码器接收拼接后的特征
            track_input = torch.cat([tracks_history, relative_pos], dim=-1)
            track_feat  = self.track_encoder(track_input)
        meas_feat = self.meas_encoder(measurements)

        # === 3. 图神经网络特征融合 ===
        layer_attns = [] if return_attn else None
        for layer in self.layers:
            if return_attn:
                track_feat, meas_feat, attn_d = layer(
                    track_feat, meas_feat, track_mask, meas_mask, return_attn=True)
                layer_attns.append(attn_d)
            else:
                track_feat, meas_feat = layer(track_feat, meas_feat, track_mask, meas_mask)

        # === 4. 计算亲和力矩阵 (Affinity Matrix) ===
        # 使用内积计算得分 [B, N, M]
        scores = torch.einsum('bnd,bmd->bnm', track_feat, meas_feat)
        scores = scores * torch.exp(self.scale) / np.sqrt(self.d_model)

        # === 5. Sinkhorn 算法 (带垃圾桶机制) ===
        # 扩展得分矩阵，增加一行一列作为垃圾桶（处理未匹配和杂波）
        # shape: [B, N+1, M+1]
        log_P = torch.zeros(B, N + 1, M + 1, device=scores.device) + self.dustbin_score
        log_P[:, :N, :M] = scores

        # 处理 Mask (将无效位置的分数设为极小值)
        invalid_track = (~track_mask).unsqueeze(2).expand(B, N, M)
        invalid_meas = (~meas_mask).unsqueeze(1).expand(B, N, M)
        invalid_matrix = invalid_track | invalid_meas
        log_P[:, :N, :M].masked_fill_(invalid_matrix, -1e9)

        # Sinkhorn 迭代 (交替归一化行列)
        for _ in range(5):  # 5次迭代足够收敛
            # 行归一化 (每个轨迹必须分配给一个量测或垃圾桶)
            log_P = log_P - torch.logsumexp(log_P, dim=2, keepdim=True)
            # 列归一化 (每个量测必须分配给一个轨迹或垃圾桶)
            log_P = log_P - torch.logsumexp(log_P, dim=1, keepdim=True)

        prob_full = torch.exp(log_P)  # 返回双随机概率矩阵

        if return_attn:
            attn_info = {
                'layer_attns':   layer_attns,          # 各层注意力权重 list
                'score_matrix':  scores.detach().cpu(),# Sinkhorn 前的得分矩阵
                'prob_matrix':   prob_full[:, :N, :M].detach().cpu(),  # 去垃圾桶的 N×M
                'prob_full':     prob_full.detach().cpu(),             # 完整 (N+1)×(M+1)
            }
            return prob_full, attn_info

        return prob_full


class TransformerMatcherWithTraining:
    """包装训练功能的类"""

    def __init__(self, state_dim=4, history_len=4, d_model=64, nhead=4,
                 num_layers=2, dropout=0.1, max_measurements=20, max_tracks=5,
                 device='cuda', learning_rate=0.001, bidirectional=True,
                 use_gru=True):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.bidirectional = bidirectional
        self.use_gru       = use_gru

        # 初始化 Sinkhorn Matcher（支持双向/单向 + GRU/Linear 切换）
        self.model = SinkhornMatcher(
            state_dim=state_dim, history_len=history_len,
            d_model=d_model, n_layers=num_layers,
            bidirectional=bidirectional,
            use_gru=use_gru
        ).to(self.device)

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

    def compute_loss(self, pred_P, true_associations, track_mask, meas_mask):
        """为Sinkhorn定制的负对数似然损失函数 (NLL Loss)"""
        B, N, M = true_associations.shape

        # 构建包含垃圾桶的完整 Ground Truth [B, N+1, M+1]
        target = torch.zeros((B, N + 1, M + 1), device=self.device)
        target[:, :N, :M] = true_associations

        # 如果一个轨迹没有匹配任何真实量测，它应该匹配到右侧的垃圾桶
        track_matched = true_associations.sum(dim=2)  # [B, N]
        target[:, :N, M] = (track_matched == 0).float()

        # 如果一个量测没有匹配任何真实轨迹，它应该匹配到底部的垃圾桶
        meas_matched = true_associations.sum(dim=1)  # [B, M]
        target[:, N, :M] = (meas_matched == 0).float()

        # 掩码控制：只对有效（非padding）的轨迹和量测计算损失
        valid_matrix = torch.zeros((B, N + 1, M + 1), device=self.device)
        # 有效的交叉区域
        valid_matrix[:, :N, :M] = track_mask.float().unsqueeze(2) * meas_mask.float().unsqueeze(1)
        # 有效的轨迹找垃圾桶
        valid_matrix[:, :N, M] = track_mask.float()
        # 有效的量测找垃圾桶
        valid_matrix[:, N, :M] = meas_mask.float()

        # 限制下界防log(0)
        pred_P = torch.clamp(pred_P, min=1e-8)

        # Focal Loss 变体 / 负对数似然
        loss = -torch.sum(target * torch.log(pred_P) * valid_matrix) / (valid_matrix.sum() + 1e-6)
        return loss

    def train_step(self, tracks_history, measurements, track_mask, measurement_mask, true_associations):
        self.model.train()
        self.optimizer.zero_grad()

        tracks_history = tracks_history.to(self.device)
        measurements = measurements.to(self.device)
        track_mask = track_mask.to(self.device).bool()
        measurement_mask = measurement_mask.to(self.device).bool()
        true_associations = true_associations.to(self.device)

        # 前向传播，获得分配概率矩阵（训练时不需要注意力权重）
        pred_P = self.model(tracks_history, measurements, track_mask, measurement_mask)

        # 计算 Sinkhorn NLL Loss (取代了原先的BCE+行列正则化)
        loss = self.compute_loss(pred_P, true_associations, track_mask, measurement_mask)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()

        return {'total_loss': loss.item(), 'cls_loss': loss.item(), 'reg_loss': 0.0}

    def evaluate(self, val_loader):
        self.model.eval()
        total_loss = 0
        all_preds, all_targets, all_masks = [], [], []

        with torch.no_grad():
            for tracks_history, measurements, track_mask, measurement_mask, true_associations in val_loader:
                tracks_history = tracks_history.to(self.device)
                measurements = measurements.to(self.device)
                track_mask = track_mask.to(self.device).bool()
                measurement_mask = measurement_mask.to(self.device).bool()
                true_associations = true_associations.to(self.device)

                pred_P = self.model(tracks_history, measurements, track_mask, measurement_mask)
                loss = self.compute_loss(pred_P, true_associations, track_mask, measurement_mask)

                total_loss += loss.item()

                # 取出真实的NxM匹配区域计算AP
                B, N, M = true_associations.shape
                valid_mask = track_mask.unsqueeze(2) & measurement_mask.unsqueeze(1)

                all_preds.append(pred_P[:, :N, :M].cpu().numpy())
                all_targets.append(true_associations.cpu().numpy())
                all_masks.append(valid_mask.cpu().numpy())

        ap = self.calculate_ap(all_preds, all_targets, all_masks)
        avg_loss = total_loss / len(val_loader)

        return {'total_loss': avg_loss, 'cls_loss': avg_loss, 'reg_loss': 0.0, 'ap': ap}

    def calculate_ap(self, all_preds, all_targets, all_masks):
        from sklearn.metrics import average_precision_score
        flat_preds = np.concatenate([p.flatten() for p in all_preds])
        flat_targets = np.concatenate([t.flatten() for t in all_targets])
        flat_masks = np.concatenate([m.flatten() for m in all_masks])

        valid_indices = np.where(flat_masks)[0]
        if len(valid_indices) == 0: return 0.0

        valid_preds = flat_preds[valid_indices]
        valid_targets = flat_targets[valid_indices]
        if np.sum(valid_targets) > 0:
            return average_precision_score(valid_targets, valid_preds)
        return 0.0

    def predict(self, tracks_history, measurements, measurement_mask=None):
        self.model.eval()
        if not isinstance(tracks_history, torch.Tensor): tracks_history = torch.FloatTensor(tracks_history)
        if not isinstance(measurements, torch.Tensor): measurements = torch.FloatTensor(measurements)

        if tracks_history.dim() == 2: tracks_history = tracks_history.unsqueeze(0)
        if measurements.dim() == 2: measurements = measurements.unsqueeze(0)

        tracks_history = tracks_history.to(self.device)
        measurements = measurements.to(self.device)

        track_mask = torch.ones(tracks_history.size(0), tracks_history.size(1), dtype=torch.bool, device=self.device)
        meas_mask = torch.ones(measurements.size(0), measurements.size(1), dtype=torch.bool, device=self.device)

        with torch.no_grad():
            pred_P = self.model(tracks_history, measurements, track_mask, meas_mask)

        # 返回去掉了垃圾桶的NxM分配概率矩阵
        B, N, M = tracks_history.size(1), measurements.size(1), 0
        probs = pred_P[0, :-1, :-1].cpu().numpy()
        return probs

    def predict_with_attn(self, tracks_history, measurements):
        """
        推理并返回注意力信息，用于可视化。
        返回：
            probs     — [N, M] 去垃圾桶的概率矩阵
            attn_info — dict，含各层注意力权重、得分矩阵等
        """
        self.model.eval()
        if not isinstance(tracks_history, torch.Tensor): tracks_history = torch.FloatTensor(tracks_history)
        if not isinstance(measurements, torch.Tensor):  measurements  = torch.FloatTensor(measurements)
        if tracks_history.dim() == 2: tracks_history = tracks_history.unsqueeze(0)
        if measurements.dim()  == 2: measurements  = measurements.unsqueeze(0)

        tracks_history = tracks_history.to(self.device)
        measurements  = measurements.to(self.device)
        track_mask = torch.ones(tracks_history.size(0), tracks_history.size(1),
                                dtype=torch.bool, device=self.device)
        meas_mask  = torch.ones(measurements.size(0),  measurements.size(1),
                                dtype=torch.bool, device=self.device)

        with torch.no_grad():
            pred_P, attn_info = self.model(
                tracks_history, measurements, track_mask, meas_mask,
                return_attn=True
            )
        probs = pred_P[0, :-1, :-1].cpu().numpy()
        return probs, attn_info

    def save_model(self, path):
        torch.save(self.model.state_dict(), path)

    def load_model(self, path):
        self.model.load_state_dict(torch.load(path, map_location=self.device))