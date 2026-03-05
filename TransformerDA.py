import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

from Tracker import KalmanTracker
from utils import calculate_tracking_metrics, track_scenario


class PositionalEncoding(nn.Module):
    """位置编码，为序列添加位置信息"""

    def __init__(self, d_model, dropout=0.1, max_len=100):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TrackEncoder(nn.Module):
    """轨迹编码器，编码轨迹历史"""

    def __init__(self, state_dim, history_len, d_model, dropout=0.1):
        super(TrackEncoder, self).__init__()
        self.state_dim = state_dim
        self.history_len = history_len
        self.d_model = d_model

        # 位置特征编码
        self.pos_encoder = nn.Linear(2, d_model // 2)
        # 速度特征编码（如果有）
        self.vel_encoder = nn.Linear(state_dim - 2, d_model // 2)
        # 位置编码
        self.pos_encoding = PositionalEncoding(d_model, dropout, max_len=history_len)

        # 自注意力层
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )

        # 特征整合层
        self.integration = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, track_history):
        batch_size, num_tracks, flat_dim = track_history.size()

        # 重塑轨迹历史为 [batch_size, num_tracks, history_len, state_dim]
        history = track_history.view(batch_size, num_tracks, self.history_len, self.state_dim)

        # 将batch和track维度合并以便处理
        history = history.view(-1, self.history_len, self.state_dim)

        # 分离位置和速度特征
        pos_features = self.pos_encoder(history[:, :, :2])
        vel_features = self.vel_encoder(history[:, :, 2:])

        # 拼接特征
        features = torch.cat([pos_features, vel_features], dim=2)

        # 添加位置编码
        features = self.pos_encoding(features)

        # 应用自注意力
        attn_output, _ = self.self_attn(
            query=features,
            key=features,
            value=features
        )

        # 特征整合
        features = features + attn_output  # 残差连接
        features = self.integration(features)

        # 提取最后一个时间步的特征作为轨迹表示
        track_features = features[:, -1]

        # 恢复原始维度
        track_features = track_features.view(batch_size, num_tracks, self.d_model)

        return track_features


class MeasurementEncoder(nn.Module):
    """测量编码器，编码当前测量"""

    def __init__(self, state_dim, d_model, dropout=0.1):
        super(MeasurementEncoder, self).__init__()
        self.state_dim = state_dim
        self.d_model = d_model

        # 位置特征编码
        self.pos_encoder = nn.Linear(2, d_model // 2)
        # 速度特征编码（如果有）
        self.vel_encoder = nn.Linear(state_dim - 2, d_model // 2)

        # 特征整合
        self.feature_integration = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # 自注意力层
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )

    def forward(self, measurements, mask=None):
        """
        编码测量数据

        参数:
        measurements: 测量数据 [batch_size, num_measurements, state_dim]
        mask: 测量掩码 [batch_size, num_measurements] - True表示有效测量

        返回:
        features: 编码后的特征 [batch_size, num_measurements, d_model]
        """
        batch_size, num_measurements, _ = measurements.size()

        # 分离位置和速度特征
        pos_features = self.pos_encoder(measurements[:, :, :2])

        # 如果有速度信息
        if self.state_dim > 2:
            vel_features = self.vel_encoder(measurements[:, :, 2:])
        else:
            # 没有速度信息，用零填充
            vel_features = torch.zeros_like(pos_features)

        # 拼接特征
        features = torch.cat([pos_features, vel_features], dim=2)

        # 特征整合
        features = self.feature_integration(features)

        # 应用自注意力
        # 修复掩码处理 - 只在需要时创建key_padding_mask
        if mask is not None:
            # 正确使用key_padding_mask，它应该是布尔型的，且～mask表示要被mask掉的位置
            key_padding_mask = ~mask
            attn_output, _ = self.self_attn(
                query=features,
                key=features,
                value=features,
                key_padding_mask=key_padding_mask  # 使用key_padding_mask而不是attn_mask
            )
        else:
            attn_output, _ = self.self_attn(
                query=features,
                key=features,
                value=features
            )

        # 残差连接
        features = features + attn_output

        return features


class TransformerMatcher(nn.Module):
    """Transformer关联匹配模型"""

    def __init__(self, state_dim=4, history_len=4, d_model=64, nhead=4,
                 num_layers=2, dropout=0.1, max_measurements=20, max_tracks=5):
        super(TransformerMatcher, self).__init__()
        self.state_dim = state_dim
        self.history_len = history_len
        self.d_model = d_model

        # 轨迹编码器
        self.track_encoder = TrackEncoder(
            state_dim=state_dim,
            history_len=history_len,
            d_model=d_model,
            dropout=dropout
        )

        # 测量编码器
        self.measurement_encoder = MeasurementEncoder(
            state_dim=state_dim,
            d_model=d_model,
            dropout=dropout
        )

        # Transformer编码器层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )

        # Transformer编码器堆叠
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # 交叉注意力层
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True
        )

        # 关联评分网络
        self.score_network = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1)
        )

        # 初始化
        self._init_weights()

    def _init_weights(self):
        """初始化模型权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # 特别处理评分网络的最后一层
        last_layer = self.score_network[-1]
        nn.init.normal_(last_layer.weight, mean=0.0, std=0.01)
        nn.init.constant_(last_layer.bias, -2.0)  # 默认偏向于"无关联"

    def forward(self, tracks_history, measurements, measurement_mask=None):
        """
        前向传播

        参数:
        tracks_history: [batch_size, num_tracks, history_len*state_dim]
        measurements: [batch_size, num_measurements, state_dim]
        measurement_mask: [batch_size, num_measurements] - True表示有效测量

        返回:
        association_matrix: [batch_size, num_tracks, num_measurements]
        """
        batch_size, num_tracks, _ = tracks_history.size()
        _, num_measurements, _ = measurements.size()

        # 如果没有提供mask，假设所有测量都有效
        if measurement_mask is None:
            measurement_mask = torch.ones(batch_size, num_measurements, dtype=torch.bool, device=tracks_history.device)
        else:
            # 确保mask是布尔类型
            measurement_mask = measurement_mask.bool()

        # 编码轨迹
        track_features = self.track_encoder(tracks_history)  # [batch_size, num_tracks, d_model]

        # 编码测量
        measurement_features = self.measurement_encoder(measurements,
                                                        measurement_mask)  # [batch_size, num_measurements, d_model]

        # 通过Transformer增强轨迹表示
        enhanced_tracks = self.transformer_encoder(track_features)  # [batch_size, num_tracks, d_model]

        # 初始化关联矩阵
        association_logits = torch.zeros(
            batch_size, num_tracks, num_measurements,
            device=tracks_history.device
        )

        # 为每个轨迹计算与所有测量的关联分数
        for i in range(num_tracks):
            # 获取当前轨迹特征
            track_feature = enhanced_tracks[:, i:i + 1, :]  # [batch_size, 1, d_model]

            # 用当前轨迹特征关注所有测量
            attn_output, _ = self.cross_attention(
                query=track_feature,
                key=measurement_features,
                value=measurement_features,
                key_padding_mask=~measurement_mask if measurement_mask is not None else None
            )  # [batch_size, 1, d_model]

            # 为每个测量计算关联分数
            for j in range(num_measurements):
                # 获取测量特征
                measurement_feature = measurement_features[:, j:j + 1, :]  # [batch_size, 1, d_model]

                # 拼接轨迹和测量特征
                combined_feature = torch.cat([
                    attn_output,  # [batch_size, 1, d_model]
                    measurement_feature  # [batch_size, 1, d_model]
                ], dim=2)  # [batch_size, 1, d_model*2]

                # 通过评分网络计算关联分数
                score = self.score_network(combined_feature).squeeze(-1)  # [batch_size, 1]

                # 保存到关联矩阵
                association_logits[:, i, j] = score.squeeze(1)

        # 应用测量掩码
        if measurement_mask is not None:
            mask_expanded = ~measurement_mask.unsqueeze(1).expand(-1, num_tracks, -1)
            association_logits = association_logits.masked_fill(mask_expanded, -1e9)

        return association_logits


class TransformerMatcherWithTraining:
    """包含训练和评估功能的Transformer匹配器"""

    def __init__(self, state_dim=4, history_len=4, d_model=64, nhead=4,
                 num_layers=2, dropout=0.1, max_measurements=20, max_tracks=5,
                 device='cuda', learning_rate=0.001):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        # 创建模型
        self.model = TransformerMatcher(
            state_dim=state_dim,
            history_len=history_len,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
            max_measurements=max_measurements,
            max_tracks=max_tracks
        ).to(self.device)

        # 优化器
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

        # 训练配置
        self.max_measurements = max_measurements
        self.max_tracks = max_tracks
        self.state_dim = state_dim
        self.history_len = history_len

    def train_step(self, tracks_history, measurements, track_mask, measurement_mask, true_associations):
        """单步训练"""
        self.model.train()
        self.optimizer.zero_grad()

        # 将数据移动到设备
        tracks_history = tracks_history.to(self.device)
        measurements = measurements.to(self.device)
        track_mask = track_mask.to(self.device)
        measurement_mask = measurement_mask.to(self.device)
        true_associations = true_associations.to(self.device)

        # 前向传播
        pred_associations = self.model(tracks_history, measurements, measurement_mask)

        # 计算损失 - 仅针对有效的轨迹和测量
        # 修复：转换浮点掩码为布尔类型
        track_mask_bool = track_mask.bool()
        measurement_mask_bool = measurement_mask.bool()
        valid_mask = track_mask_bool.unsqueeze(2) & measurement_mask_bool.unsqueeze(1)

        # 二分类交叉熵损失
        bce_loss = F.binary_cross_entropy_with_logits(
            pred_associations,
            true_associations,
            reduction='none'
        )

        # 应用掩码
        masked_loss = bce_loss * valid_mask.float()
        cls_loss = masked_loss.sum() / (valid_mask.sum() + 1e-6)

        # 正则化损失 - 确保一对一关联
        pred_probs = torch.sigmoid(pred_associations)

        # 行求和正则化 - 每个轨迹最多关联一个测量
        row_sum = pred_probs.sum(dim=2)
        row_reg = F.relu(row_sum - 1.0).mean()

        # 列求和正则化 - 每个测量最多被一个轨迹关联
        col_sum = pred_probs.sum(dim=1)
        col_reg = F.relu(col_sum - 1.0).mean()

        # 总损失
        reg_loss = row_reg + col_reg
        total_loss = cls_loss * 5.0 + reg_loss * 1.0

        # 反向传播
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
        self.optimizer.step()

        return {
            'total_loss': total_loss.item(),
            'cls_loss': cls_loss.item(),
            'reg_loss': reg_loss.item()
        }

    def evaluate(self, val_loader):
        """评估模型"""
        self.model.eval()
        total_loss = 0
        cls_loss = 0
        reg_loss = 0

        all_preds = []
        all_targets = []
        all_masks = []

        with torch.no_grad():
            for tracks_history, measurements, track_mask, measurement_mask, true_associations in val_loader:
                # 将数据移动到设备
                tracks_history = tracks_history.to(self.device)
                measurements = measurements.to(self.device)
                track_mask = track_mask.to(self.device)
                measurement_mask = measurement_mask.to(self.device)
                true_associations = true_associations.to(self.device)

                # 前向传播
                pred_associations = self.model(tracks_history, measurements, measurement_mask)

                # 计算损失 - 修复掩码类型
                track_mask_bool = track_mask.bool()
                measurement_mask_bool = measurement_mask.bool()
                valid_mask = track_mask_bool.unsqueeze(2) & measurement_mask_bool.unsqueeze(1)

                # 二分类交叉熵损失
                bce_loss = F.binary_cross_entropy_with_logits(
                    pred_associations,
                    true_associations,
                    reduction='none'
                )

                # 应用掩码
                masked_loss = bce_loss * valid_mask.float()
                batch_cls_loss = masked_loss.sum() / (valid_mask.sum() + 1e-6)

                # 正则化损失
                pred_probs = torch.sigmoid(pred_associations)
                row_sum = pred_probs.sum(dim=2)
                row_reg = F.relu(row_sum - 1.0).mean()
                col_sum = pred_probs.sum(dim=1)
                col_reg = F.relu(col_sum - 1.0).mean()

                batch_reg_loss = row_reg + col_reg
                batch_total_loss = batch_cls_loss * 5.0 + batch_reg_loss * 1.0

                # 累加损失
                total_loss += batch_total_loss.item()
                cls_loss += batch_cls_loss.item()
                reg_loss += batch_reg_loss.item()

                # 收集预测和真实值用于计算AP
                all_preds.append(torch.sigmoid(pred_associations).cpu().numpy())
                all_targets.append(true_associations.cpu().numpy())
                all_masks.append(valid_mask.cpu().numpy())

        # 计算AP
        ap = self.calculate_ap(all_preds, all_targets, all_masks)

        # 计算平均损失
        num_batches = len(val_loader)
        return {
            'total_loss': total_loss / num_batches,
            'cls_loss': cls_loss / num_batches,
            'reg_loss': reg_loss / num_batches,
            'ap': ap
        }

    def evaluate_tracking(self, val_loader, history_len=4, distance_threshold=20.0):
        """使用跟踪指标评估模型"""
        self.model.eval()

        # 初始化跟踪器（使用较低的关联阈值）
        tracker = KalmanTracker(
            matcher=self,
            history_len=history_len,
            score_threshold=0.2,  # 降低关联阈值
            max_miss_count=10  # 增加最大丢失次数
        )

        all_mota = []
        all_motp = []
        all_precision = []
        all_recall = []

        print("\n使用跟踪指标评估模型...")

        # 遍历验证数据
        for batch_idx, (tracks_history, measurements, track_mask, measurement_mask, true_associations) in enumerate(
                val_loader):
            if batch_idx >= 5:  # 只评估前5个批次以节省时间
                break

            # 将数据转移到CPU上处理
            tracks_history = tracks_history.cpu().numpy()
            measurements = measurements.cpu().numpy()
            track_mask = track_mask.cpu().numpy()

            # 只处理每个批次的第一个样本
            sample_idx = 0

            # 提取有效轨迹
            valid_track_indices = np.where(track_mask[sample_idx] > 0.5)[0]
            valid_tracks = tracks_history[sample_idx, valid_track_indices]

            # 重新构造轨迹历史为每个时间步的状态
            num_tracks = len(valid_tracks)
            track_states = []

            for i in range(num_tracks):
                # 将展平的轨迹历史重组为时间序列
                track = []
                for j in range(history_len):
                    start_idx = j * 4
                    end_idx = (j + 1) * 4
                    track.append(valid_tracks[i, start_idx:end_idx])
                track_states.append(np.array(track))

            # 构造一系列测量
            num_time_steps = 10  # 假设测试10个时间步
            all_measurements = []

            # 使用提供的当前测量作为第一个测量
            current_meas = measurements[sample_idx]
            valid_meas_indices = np.where(measurement_mask[sample_idx])[0]
            valid_meas = current_meas[valid_meas_indices]

            # 复制该测量几次以创建时间序列
            for t in range(num_time_steps):
                # 添加一些随机噪声以模拟不同时间步的测量
                noise = np.random.normal(0, 2.0, valid_meas.shape)
                noisy_meas = valid_meas + noise
                all_measurements.append(noisy_meas)

            # 跟踪场景
            tracking_results = track_scenario(
                tracker, track_states, all_measurements, history_len
            )

            # 计算跟踪指标
            metrics = calculate_tracking_metrics(
                track_states, tracking_results, history_len,
                distance_threshold=distance_threshold
            )

            # 收集指标
            all_mota.append(metrics['mota'])
            all_motp.append(metrics['motp'])
            all_precision.append(metrics['precision'])
            all_recall.append(metrics['recall'])

            print(f"批次 {batch_idx} - MOTA: {metrics['mota']:.4f}, MOTP: {metrics['motp']:.4f}, "
                  f"精确率: {metrics['precision']:.4f}, 召回率: {metrics['recall']:.4f}")

        # 计算平均指标
        avg_mota = np.mean(all_mota) if all_mota else 0.0
        avg_motp = np.mean(all_motp) if all_motp else 0.0
        avg_precision = np.mean(all_precision) if all_precision else 0.0
        avg_recall = np.mean(all_recall) if all_recall else 0.0

        print(f"\n验证集跟踪性能:")
        print(f"平均MOTA: {avg_mota:.4f}")
        print(f"平均MOTP: {avg_motp:.4f}")
        print(f"平均精确率: {avg_precision:.4f}")
        print(f"平均召回率: {avg_recall:.4f}")

        return {
            'mota': avg_mota,
            'motp': avg_motp,
            'precision': avg_precision,
            'recall': avg_recall
        }
    def calculate_ap(self, all_preds, all_targets, all_masks):
        """计算平均精度 (AP)"""
        from sklearn.metrics import average_precision_score

        # 展平
        flat_preds = np.concatenate([p.flatten() for p in all_preds])
        flat_targets = np.concatenate([t.flatten() for t in all_targets])
        flat_masks = np.concatenate([m.flatten() for m in all_masks])

        # 只保留有效部分
        valid_indices = np.where(flat_masks)[0]
        if len(valid_indices) == 0:
            return 0.0

        valid_preds = flat_preds[valid_indices]
        valid_targets = flat_targets[valid_indices]

        # 计算AP
        if np.sum(valid_targets) > 0:
            ap = average_precision_score(valid_targets, valid_preds)
        else:
            ap = 0.0

        return ap

    def save_model(self, path):
        """保存模型"""
        torch.save(self.model.state_dict(), path)

    def load_model(self, path):
        """加载模型"""
        self.model.load_state_dict(torch.load(path, map_location=self.device))

    def predict(self, tracks_history, measurements, measurement_mask=None):
        """预测关联矩阵"""
        self.model.eval()

        # 转换为Tensor
        if not isinstance(tracks_history, torch.Tensor):
            tracks_history = torch.FloatTensor(tracks_history)
        if not isinstance(measurements, torch.Tensor):
            measurements = torch.FloatTensor(measurements)
        if measurement_mask is not None and not isinstance(measurement_mask, torch.Tensor):
            measurement_mask = torch.BoolTensor(measurement_mask)

        # 添加批次维度
        if tracks_history.dim() == 2:
            tracks_history = tracks_history.unsqueeze(0)
        if measurements.dim() == 2:
            measurements = measurements.unsqueeze(0)
        if measurement_mask is not None and measurement_mask.dim() == 1:
            measurement_mask = measurement_mask.unsqueeze(0)

        # 移动到设备
        tracks_history = tracks_history.to(self.device)
        measurements = measurements.to(self.device)
        if measurement_mask is not None:
            measurement_mask = measurement_mask.to(self.device)

        with torch.no_grad():
            pred_associations = self.model(tracks_history, measurements, measurement_mask)
            association_probs = torch.sigmoid(pred_associations)

        # 返回关联概率
        return association_probs.cpu().numpy()[0]  # 返回第一个批次的结果