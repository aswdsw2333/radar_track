"""
gru_encoder.py
==============
GRU 时序历史编码器（GRU Track Encoder）

替换原 SinkhornMatcher 里的 flatten + Linear 编码方式。

原版：
  history [B,N,4帧×4维] → flatten → [B,N,16] → Linear(16+2→64) → track_feat

新版：
  history [B,N,4帧×4维] → reshape [B,N,4帧,4维] → GRU → h_last [B,N,64]
    ↑ 保留帧间顺序，对非线性机动（CT/S型）建模更准
  KF残差 relative_pos [B,N,2] → Linear(2→64) → residual_feat
  track_feat = h_last + residual_feat

优点：
  1. 时序信息显式建模，对 CT / S型 等非线性场景友好
  2. 参数量略少（GRU 4→64 比 Linear 18→64 参数更少）
  3. 可扩展 history_len 而不改其他代码

使用方式：
  from gru_encoder import GRUTrackEncoder
  # 在 SinkhornMatcher 里替换 self.track_encoder
"""
import torch
import torch.nn as nn


class GRUTrackEncoder(nn.Module):
    """
    GRU 时序历史编码器

    输入：
      history   [B, N, history_len * state_dim]  原始展平历史（与旧接口兼容）
      residual  [B, N, 2]                         KF 预测位置残差

    输出：
      track_feat [B, N, d_model]

    参数：
      state_dim    : 单帧状态维度，默认 4 (x,y,vx,vy)
      history_len  : 历史帧数，默认 4
      d_model      : 输出特征维度
      n_layers     : GRU 层数，默认 1
      dropout      : GRU 层间 dropout（n_layers>1 时生效）
      use_bidir    : 是否用双向 GRU（对短序列帮助不大，默认 False）
    """
    def __init__(self, state_dim=4, history_len=4, d_model=64,
                 n_layers=1, dropout=0.0, use_bidir=False):
        super().__init__()
        self.state_dim   = state_dim
        self.history_len = history_len
        self.d_model     = d_model
        self.use_bidir   = use_bidir

        # 输入 embedding：把 4 维状态升到 d_model，缓解 GRU 起步信号弱的问题
        self.input_embed = nn.Linear(state_dim, d_model)

        # GRU 主干
        self.gru = nn.GRU(
            input_size  = d_model,
            hidden_size = d_model,
            num_layers  = n_layers,
            batch_first = True,
            dropout     = dropout if n_layers > 1 else 0.0,
            bidirectional = use_bidir,
        )

        # 双向时输出是 2*d_model，需要投影回 d_model
        gru_out = d_model * (2 if use_bidir else 1)
        self.gru_proj = nn.Linear(gru_out, d_model) if use_bidir else nn.Identity()

        # KF 运动残差嵌入（保留原有运动先验机制）
        self.residual_embed = nn.Sequential(
            nn.Linear(2, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model)
        )

        # 输出 LayerNorm
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, history: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        """
        前向传播
          history  : [B, N, history_len * state_dim]
          residual : [B, N, 2]
          return   : [B, N, d_model]
        """
        B, N, _ = history.shape
        # 1. 还原时序结构 [B, N, L, state_dim]
        seq = history.view(B, N, self.history_len, self.state_dim)

        # 2. 合并 B 和 N 维度，方便送入 GRU (GRU 要求 3D 输入)
        seq = seq.view(B * N, self.history_len, self.state_dim)

        # 3. 输入 embedding
        seq_embed = self.input_embed(seq)                 # [B*N, L, d_model]

        # 4. GRU 前向
        gru_out, h_last = self.gru(seq_embed)             # gru_out: [B*N, L, d_model(*2)]
        # 取最后一帧的输出（包含整个序列信息）
        last_out = gru_out[:, -1, :]                      # [B*N, d_model(*2)]
        last_out = self.gru_proj(last_out)                # [B*N, d_model]

        # 5. 恢复 batch 结构
        h_track = last_out.view(B, N, self.d_model)       # [B, N, d_model]

        # 6. 融合 KF 残差
        h_residual = self.residual_embed(residual)        # [B, N, d_model]
        out = self.out_norm(h_track + h_residual)

        return out


# ══════════════════════════════════════════════════════
# 快速单元测试
# ══════════════════════════════════════════════════════
if __name__ == '__main__':
    print("=" * 55)
    print("  GRUTrackEncoder 单元测试")
    print("=" * 55)

    B, N, hl, sd, dm = 8, 5, 4, 4, 64
    encoder = GRUTrackEncoder(state_dim=sd, history_len=hl, d_model=dm)

    history  = torch.randn(B, N, hl * sd)
    residual = torch.randn(B, N, 2)

    out = encoder(history, residual)
    assert out.shape == (B, N, dm), f"形状错误: {out.shape}"
    print(f"  ✓ 输入形状: history={history.shape}, residual={residual.shape}")
    print(f"  ✓ 输出形状: {out.shape}")
    print(f"  ✓ 参数量  : {sum(p.numel() for p in encoder.parameters()):,}")

    # 对比原版 Linear 参数量
    linear_version = torch.nn.Sequential(
        torch.nn.Linear(hl * sd + 2, dm * 2), torch.nn.GELU(),
        torch.nn.Linear(dm * 2, dm), torch.nn.LayerNorm(dm)
    )
    print(f"  对比 Linear 版本: {sum(p.numel() for p in linear_version.parameters()):,} 参数")

    # 反向传播测试
    loss = out.mean()
    loss.backward()
    print(f"  ✓ 反向传播正常")
    print("=" * 55)
