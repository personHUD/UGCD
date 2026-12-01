import torch
import torch.nn as nn
from mamba_ssm import Mamba
from .basic import RMSNorm

# ===================== 标准Mamba块 =====================
class MambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.mamba = Mamba(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            dt_rank=min(d_model // 16, 64)
        )
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, a=None, b=None):
        residual = x
        x = self.mamba(self.norm(x))
        ###### 条件调制加入每层中
        if a is not None and b is not None:
            x = a * x + b
        x = self.dropout(x)
        return x + residual


# ===================== MLP块（用于消融实验 w/o Mamba） =====================
class MLPBlock(nn.Module):
    """与 MambaBlock 等深的 MLP 替代，用于对比 SSM 效果"""
    def __init__(self, d_model, expansion_factor=2):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * expansion_factor),
            nn.GELU(),
            nn.Linear(d_model * expansion_factor, d_model),
        )
        self.dropout = nn.Dropout(0.1)

    def forward(self, x, a=None, b=None):
        residual = x
        x = self.mlp(self.norm(x))
        # 条件调制（与 MambaBlock 保持接口一致）
        if a is not None and b is not None:
            x = a * x + b
        x = self.dropout(x)
        return x + residual


# ===================== 噪声预测器（支持 Mamba / MLP 切换） =====================
class MambaNoisePredictor(nn.Module):
    def __init__(self, input_dim, data_dim, mamba_dim, hidden_dim,
                 num_mamba_layers=1, kernel_size=3, dropout=0.1, use_mamba=True,
                 embedding_dim=128):
        super().__init__()
        self.num_mamba_layers = num_mamba_layers
        self.mamba_dim = mamba_dim

        # 输入维度映射
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, mamba_dim),
            RMSNorm(mamba_dim),
            nn.GELU()
        )

        # 调制 MLP：h_cond [B,L,embedding_dim] → 每层 a,b [B,L,mamba_dim]
        self.modulation_mlp = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_mamba_layers * 2 * mamba_dim)
        )

        block_cls = MambaBlock if use_mamba else MLPBlock
        self.mamba_layers = nn.ModuleList([block_cls(mamba_dim) for _ in range(num_mamba_layers)])
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(mamba_dim, hidden_dim, kernel_size=kernel_size, padding=kernel_size//2),
            nn.InstanceNorm1d(hidden_dim, affine=True),
            nn.GELU()
        )
        # temporal_conv is retained for checkpoint-key compatibility but is
        # intentionally bypassed below; the active stream has mamba_dim channels.
        self.final_proj = nn.Linear(mamba_dim, data_dim)

    def forward(self, x, h_cond=None):
        """
        x:加噪数据 [B, L, data_dim]
        h_cond: 融合后的条件嵌入 [B, L, embedding_dim]
        """
        B, L, _ = x.shape

        x = self.input_proj(x)

        # 条件计算每层的调制参数
        if h_cond is not None:
            mod_params = self.modulation_mlp(h_cond) 
            mod_params = mod_params.view(B, L, self.num_mamba_layers, 2, self.mamba_dim)
            # 把 MLP 输出的一长串调制参数(B,L,num_mamba_layers*2*mamba_dim)
            # 拆成(B,L,每层Mamba,scale/shift,mamba隐藏维度)
        else:
            mod_params = None

        # 逐层注入调制参数
        for i, layer in enumerate(self.mamba_layers):
            if mod_params is not None:
                a = mod_params[:, :, i, 0, :]  # [B, L, mamba_dim]
                b = mod_params[:, :, i, 1, :]  # [B, L, mamba_dim]
            else:
                a, b = None, None
            x = layer(x, a, b)

        # 时序卷积输出
        # x = self.temporal_conv(x.transpose(1, 2)).transpose(1, 2)
        return self.final_proj(x)




# 用于消融实验的unet预测
import torch.nn.functional as F

class UNetBlock(nn.Module):
    def __init__(
        self, in_channels, out_channels,
        embedding_dim, hidden_dim,
        kernel_size=3, dropout=0.1,
    ):
        super().__init__()
        padding = kernel_size // 2

        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, out_channels,kernel_size, padding=padding,),
            nn.GELU(),
            nn.Conv1d(out_channels, out_channels,kernel_size, padding=padding,),
        )

        self.residual = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, 1)
        )

        # 每个块分别生成自己的条件缩放 a 和偏移 b。
        self.condition = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * out_channels),
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, h_cond=None):
        residual = self.residual(x)
        x = self.conv(x)

        if h_cond is not None:
            ab = self.condition(h_cond).transpose(1, 2)
            ab = F.interpolate(ab,size=x.size(-1),mode="linear",align_corners=False,)
            a, b = ab.chunk(2, dim=1)
            x = a * x + b
        return residual + self.dropout(x)
class UNetDown(nn.Module):
    def __init__(
        self, in_channels, out_channels,
        embedding_dim, hidden_dim,
        kernel_size=3, dropout=0.1,
    ):
        super().__init__()
        self.pool = nn.AvgPool1d(kernel_size=2, ceil_mode=True)
        self.block = UNetBlock(in_channels, out_channels,embedding_dim, hidden_dim,kernel_size, dropout,)
    def forward(self, x, h_cond=None):
        return self.block(self.pool(x), h_cond)

class UNetUp(nn.Module):
    def __init__(
        self, in_channels, skip_channels, out_channels,
        embedding_dim, hidden_dim,
        kernel_size=3, dropout=0.1,
    ):
        super().__init__()
        self.block = UNetBlock(in_channels + skip_channels,out_channels,embedding_dim, hidden_dim,kernel_size, dropout,)

    def forward(self, x, skip, h_cond=None):
        x = F.interpolate(
            x,
            size=skip.size(-1),
            mode="linear",
            align_corners=False,
        )
        x = torch.cat([x, skip], dim=1)
        return self.block(x, h_cond)


class UNet1D(nn.Module):
    def __init__(
        self, channels, embedding_dim=128, hidden_dim=128,
        kernel_size=3, dropout=0.1,
    ):
        super().__init__()
        c = channels
        args = dict(
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            kernel_size=kernel_size,
            dropout=dropout,
        )
        self.input_block = UNetBlock(c, c, **args)
        self.down1 = UNetDown(c, 2 * c, **args)
        self.down2 = UNetDown(2 * c, 4 * c, **args)
        self.down3 = UNetDown(4 * c, 4 * c, **args)
        self.mid = UNetBlock(4 * c, 4 * c, **args)
        self.up3 = UNetUp(4 * c, 4 * c, 2 * c, **args)
        self.up2 = UNetUp(2 * c, 2 * c, c, **args)
        self.up1 = UNetUp(c, c, c, **args)
    def forward(self, x, h_cond=None):
        x = x.transpose(1, 2)
        x0 = self.input_block(x, h_cond)   
        x1 = self.down1(x0, h_cond)       
        x2 = self.down2(x1, h_cond)    
        x3 = self.down3(x2, h_cond)
        x = self.mid(x3, h_cond)
        x = self.up3(x, x2, h_cond)
        x = self.up2(x, x1, h_cond)
        x = self.up1(x, x0, h_cond)
        return x.transpose(1, 2) 
    
class MambaNoisePredictorUnet(nn.Module):
    def __init__(
        self, input_dim, data_dim, mamba_dim, hidden_dim,
        num_mamba_layers=1, kernel_size=3, dropout=0.1,
        use_mamba=True, embedding_dim=128,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, mamba_dim),
            RMSNorm(mamba_dim),
            nn.GELU(),
        )
        self.unet = UNet1D(
            channels=mamba_dim,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            kernel_size=kernel_size,
            dropout=dropout,
        )

        self.final_proj = nn.Linear(mamba_dim, data_dim)

    def forward(self, x, h_cond=None):
        x = self.input_proj(x)
        x = self.unet(x, h_cond)
        return self.final_proj(x)