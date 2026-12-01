# -*- coding: utf-8 -*-
import os
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import mamba_ssm
from mamba_ssm.ops import selective_scan_interface
from torch import optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from model.CTD_Mamba_Diff.lib.condition_vae import SeqConditionCVAE
from model.CTD_Mamba_Diff.modules.tsp_encoder import TSPEncoder
from model.CTD_Mamba_Diff.modules.basic import SinusoidalEmbedding, ConditionEncoder, RMSNorm
from model.CTD_Mamba_Diff.modules.mamba_blocks import MambaNoisePredictor


def debug_tensor(name, tensor):
    """调试函数，保留"""
    if tensor is None:
        print(f"[DEBUG] {name}: None")
        return
    t = tensor.detach().cpu()
    info = (
        f"[DEBUG] {name} | shape={tuple(t.shape)} | "
        f"min={t.min():.6f} | max={t.max():.6f} | "
        f"mean={t.mean():.6f} | std={t.std():.6f}"
    )
    print(info)
    if t.is_floating_point():
        if torch.isnan(t).any():
            print(f"[ERROR] {name} 包含 NaN！！！")
        if not torch.isfinite(t).all():
            print(f"[ERROR] {name} 包含 Inf 或 -Inf！！！")


# ===================== EMA（指数移动平均） =====================
class EMA:
    """维护模型参数的滑动平均，在生成时使用以获得更稳定结果"""
    def __init__(self, model, decay=0.9999):
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def add_params(self, model):
        """为新解冻的参数初始化 EMA 影子变量"""
        for name, param in model.named_parameters():
            if param.requires_grad and name not in self.shadow:
                self.shadow[name] = param.data.clone()

    def update(self, model):
        """训练步后更新 EMA"""
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = self.shadow[name] * self.decay + param.data * (1.0 - self.decay)

    def apply(self, model):
        """保存原始参数并切换到 EMA 参数（生成前调用）"""
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]

    def restore(self, model):
        """切回原始参数（生成后调用）"""
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data = self.backup[name]
        self.backup = {}


class CTD_Mamba_Diff(nn.Module):
    def __init__(self, opt, train_data):
        super().__init__()
        print(f"[MambaBackend] package={mamba_ssm.__file__} | "
              f"scan={selective_scan_interface.__file__}")
        self.opt = opt
        self.train_data = train_data
        # 训练数据转为张量，但不立即移到设备（在训练时再移）
        self.real_train_tensor = torch.tensor(train_data, dtype=torch.float32)

        # 读取配置参数
        self.seq_len = getattr(opt, 'seq_len')
        self.mamba_dim = getattr(opt, 'mamba_dim')
        self.hidden_dim = getattr(opt, 'hidden_dim')
        self.data_dim = getattr(opt, 'data_dim')
        self.embedding_dim = getattr(opt, 'embedding_dim')
        self.T = getattr(opt, 'diffusion_steps')
        self.condition_dim = getattr(opt, 'condition_dim')
        self.data_name = getattr(opt, 'data_name', '').lower()
        self.skip_vae_loading = False
        self.prediction_type = getattr(opt, 'prediction_type', 'epsilon')  # 'epsilon' or 'v'

        # 设备配置
        device_name = getattr(opt, 'device', 'cuda:0')
        self.device = torch.device(device_name if torch.cuda.is_available() else 'cpu')

        # ===================== 子模块定义 =====================
        # 时间步嵌入（扩散步编码）
        self.time_embedding = SinusoidalEmbedding(self.embedding_dim)

        # 条件编码器（将VAE隐变量映射到嵌入维度）
        vae_latent_dim = getattr(opt, 'vae_latent_dim', 32)
        self.condition_encoder = ConditionEncoder(
            condition_dim=vae_latent_dim,
            embedding_dim=self.embedding_dim,
            dropout=getattr(opt, 'condition_dropout', 0.1)
        )

        # 条件VAE（用于连续条件编码）
        self.condition_vae = SeqConditionCVAE(
            condition_dim=self.condition_dim,
            latent_dim=vae_latent_dim,
            hidden_dim=getattr(opt, 'vae_hidden_dim', 128),
            seq_len=self.seq_len,
            use_skip=getattr(opt, 'vae_use_skip', True)
        )

        # 加载预训练VAE权重（若存在）
        self.vae_loaded = self.skip_vae_loading  # 是否加载预训练VAE
        if not self.skip_vae_loading:
            vae_ckpt = getattr(opt, 'condition_vae_ckpt', None)
            if vae_ckpt:
                vae_ckpt_path = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    'lib', vae_ckpt
                )
                if os.path.exists(vae_ckpt_path):
                    try:
                        state_dict = torch.load(vae_ckpt_path, map_location='cpu')
                        self.condition_vae.load_state_dict(state_dict)
                        self.vae_loaded = True
                        print(f"[VAE] 成功加载检查点: {vae_ckpt_path}")
                    except Exception as e:
                        print(f"[VAE] 加载检查点失败（将随扩散模型联合训练）: {e}")

        # VAE有预训练权重则冻结；否则用轻量线性投影替代VAE（减少参数量）
        if self.vae_loaded:
            self.condition_vae.eval()
            for p in self.condition_vae.parameters():
                p.requires_grad = False
            print("[VAE] 预训练VAE已冻结")
        elif not self.skip_vae_loading:
            # 直接用线性层将条件映射到嵌入空间，替代VAE编码器
            self.direct_cond_proj = nn.Linear(self.condition_dim, self.embedding_dim)
            print("[VAE] 未找到预训练VAE → 使用轻量线性投影（condition_dim→embedding_dim）")

        # 条件与时间步融合模块
        self.condition_fusion = nn.Sequential(
            nn.Linear(self.embedding_dim * 2, self.embedding_dim),
            RMSNorm(self.embedding_dim),
            nn.GELU(),
            nn.Linear(self.embedding_dim, self.embedding_dim)
        )

        # 噪声预测器  （x_t直接进Mamba，条件通过FiLM调制注入每层）
        self.noise_predictor = MambaNoisePredictor(
            input_dim=self.data_dim,
            data_dim=self.data_dim,
            mamba_dim=self.mamba_dim,
            hidden_dim=self.hidden_dim,
            num_mamba_layers=getattr(opt, 'mamba_num_layers', 1),
            kernel_size=3,
            dropout=0.1,
            use_mamba=getattr(opt, 'use_mamba', True),
            embedding_dim=self.embedding_dim,
        )

        # ===================== 扩散参数初始化 =====================
        self._init_diffusion_params()

        # 数据统计量（用于分布匹配，可选）
        self.real_train_tensor = self.real_train_tensor.to(self.device)
        self.real_min = self.real_train_tensor.min()
        self.real_max = self.real_train_tensor.max()
        self.mu_true = self.real_train_tensor.mean([0, 1], keepdim=True)
        self.var_true = self.real_train_tensor.var([0, 1], keepdim=True, unbiased=False)
        self.std_true = torch.sqrt(self.var_true)
        self.train_tensor_std = (self.real_train_tensor - self.mu_true) / (self.std_true + 1e-6)

        # 将所有模块移到目标设备
        self.to(self.device)

    def _init_diffusion_params(self):
        """
        初始化扩散过程所需的参数，参考标准DDPM实现。
        使用register_buffer确保参数随模型移动设备。
        支持 cosine / linear 两种噪声调度。
        """
        T = self.T
        opt = self.opt
        s = float(getattr(opt, 'cosine_s', 0.008))  # 余弦调度偏移
        beta_min = float(getattr(opt, 'beta_min', 0.0001))
        beta_max = float(getattr(opt, 'beta_max', 0.02))
        noise_schedule = getattr(opt, 'noise_schedule', 'cosine')

        if noise_schedule == 'linear':
            # 线性调度：β_t 从 beta_min 到 beta_max 线性增长
            betas = torch.linspace(beta_min, beta_max, T)
            betas = torch.cat([torch.zeros(1), betas], dim=0)      # β_0 = 0
            alphas = 1.0 - betas
            alphas_cumprod = torch.cumprod(alphas, dim=0)          # ᾱ_t = ∏_{s=1}^t α_s
        else:
            # 余弦调度 (Nichol & Dhariwal, 2021)
            steps = T + 1
            t = torch.arange(steps, dtype=torch.float32)
            alpha_bar = torch.cos(((t / T) + s) / (1 + s) * torch.pi * 0.5) ** 2
            alpha_bar = alpha_bar / alpha_bar[0]
            betas = torch.clamp(1 - (alpha_bar[1:] / alpha_bar[:-1]), min=beta_min, max=beta_max)
            betas = torch.cat([torch.zeros(1), betas], dim=0)      # β_0 = 0
            alphas = 1.0 - betas
            alphas_cumprod = torch.cumprod(alphas, dim=0)          # ᾱ_t

        # 计算后验方差：β_t * (1 - ᾱ_{t-1}) / (1 - ᾱ_t)
        posterior_variance = betas[1:] * (1 - alphas_cumprod[:-1]) / (1 - alphas_cumprod[1:])

        # 注册为buffer
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer('posterior_variance', posterior_variance)

    def forward(self, x, conditions=None, t=None, use_condition=False, training=True):
        """
        前向传播：给定带噪数据x_t，时间步t，可选条件，预测噪声 ε。
        """
        B, L, F = x.shape
        x = x.to(self.device)

        # 处理条件
        if use_condition and conditions is not None:
            conditions = conditions.to(self.device)
            if self.vae_loaded:
                # Freeze VAE statistics as well as parameters. Respect an outer
                # no_grad context, but allow explicitly unfrozen VAE fine-tuning.
                vae_trainable = any(p.requires_grad for p in self.condition_vae.parameters())
                if not vae_trainable:
                    self.condition_vae.eval()
                with torch.set_grad_enabled(torch.is_grad_enabled() and vae_trainable):
                    mu, logvar = self.condition_vae.encode(conditions)
                    z = self.condition_vae.reparameterize(mu, logvar)
                # This encoder belongs to the trainable diffusion backbone.
                h_c = self.condition_encoder(z)
            else:
                # 无VAE时直接用线性投影（更轻量，适合小数据集）
                if hasattr(self, 'direct_cond_proj'):
                    h_c = self.direct_cond_proj(conditions)
                else:
                    # 回退：用condition_encoder直接映射
                    h_c = self.condition_encoder(conditions)
            if h_c.dim() == 2:
                h_c = h_c.unsqueeze(1).expand(-1, L, -1)
        else:
            h_c = torch.zeros(B, L, self.embedding_dim, device=self.device)

        # 时间步嵌入
        if t is not None:
            t = t.to(self.device)
            h_t = self.time_embedding(t)
            if h_t.dim() == 2:
                h_t = h_t.unsqueeze(1).expand(-1, L, -1)
        else:
            h_t = torch.zeros(B, L, self.embedding_dim, device=self.device)

        # 条件与时间步融合
        h_cond = self.condition_fusion(torch.cat([h_c, h_t], dim=-1))

        ### 直接输入Mamba
        eps_theta = self.noise_predictor(x, h_cond)

        return eps_theta

    def diffusion_forward(self, x0, t, noise=None):
        """
        前向扩散过程：q(x_t | x_0)
        返回 (x_t, target) — target = ε (epsilon预测) 或 v (v预测)
        v = sqrt(ᾱ_t) * ε - sqrt(1-ᾱ_t) * x0
        """
        x0 = x0.to(self.device)
        t = t.to(self.device)
        if noise is None:
            noise = torch.randn_like(x0, device=self.device)
        sqrt_a = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_1ma = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
        xt = sqrt_a * x0 + sqrt_1ma * noise
        if self.prediction_type == 'v':
            target = sqrt_a * noise - sqrt_1ma * x0  # v-prediction target
        else:
            target = noise  # ε-prediction target
        return xt, target

    def train_diff(self, conditions=None):
        """训练扩散模型"""
        self.train()
        opt = self.opt
        optimizer = optim.AdamW(self.parameters(), lr=float(opt.lr), weight_decay=float(getattr(opt, 'weight_decay', 1e-5)))

        # 使用配置中的 lr_scheduler_params（若存在），否则使用默认 T_max=opt.epochs
        lr_scheduler_params = getattr(opt, 'lr_scheduler_params', None)
        if lr_scheduler_params:
            scheduler = CosineAnnealingLR(optimizer, **lr_scheduler_params)
        else:
            scheduler = CosineAnnealingLR(optimizer, T_max=opt.epochs)

        train_tensor = self.train_tensor_std.to(self.device)
        if conditions is not None:
            conditions = conditions.to(self.device)
            dataset = torch.utils.data.TensorDataset(train_tensor, conditions)
        else:
            dataset = torch.utils.data.TensorDataset(train_tensor)

        dataloader = torch.utils.data.DataLoader(
            dataset, batch_size=opt.batch_size, shuffle=True, drop_last=True
        )

        best_loss = float('inf')
        early_stop_counter = 0
        patience = getattr(opt, 'early_stop_patience', 30)

        # 逐 epoch 持久化训练损失。每轮都立即追加并关闭文件，
        # 即使触发早停或后续流程异常，已完成的训练记录也不会丢失。
        ckpt_dir = getattr(opt, 'checkpoint_dir', './checkpoints')
        os.makedirs(ckpt_dir, exist_ok=True)
        loss_log_path = os.path.join(ckpt_dir, "training_loss.csv")
        with open(loss_log_path, 'w', newline='', encoding='utf-8-sig') as log_file:
            csv.writer(log_file).writerow([
                'epoch', 'loss', 'learning_rate', 'best_loss',
                'improved', 'early_stop_counter'
            ])
        print(f"[Train Log] 损失日志已创建: {loss_log_path}")

        # EMA 初始化
        ema_decay = getattr(opt, 'ema_decay', 0.9999)
        ema = EMA(self, decay=ema_decay)

        accum_steps = getattr(opt, 'grad_accumulation_steps', 1)
        effective_batch = opt.batch_size * accum_steps
        print(f"[Train] batch_size={opt.batch_size}, accum_steps={accum_steps}, effective_batch={effective_batch}")

        for epoch in range(opt.epochs):
            total_loss = 0.0

            # 若VAE已冻结且达到解冻轮次，则解冻VAE参与联合训练
            if hasattr(self, 'condition_vae') and not getattr(self, 'vae_unfrozen', False):
                unfreeze_epoch = getattr(opt, 'vae_unfreeze_epoch', 0)
                if unfreeze_epoch > 0 and epoch >= unfreeze_epoch:
                    self.condition_vae.train()
                    for p in self.condition_vae.parameters():
                        p.requires_grad = True
                    self.vae_unfrozen = True
                    ema.add_params(self)
                    print(f"[VAE] 已解冻，开始联合微调 (epoch {epoch+1})")

            optimizer.zero_grad()
            for step, batch in enumerate(dataloader):
                if len(batch) == 2:
                    x0, cond = batch[0].to(self.device), batch[1].to(self.device)
                else:
                    x0, cond = batch[0].to(self.device), None

                t = torch.randint(1, self.T + 1, (x0.shape[0],), device=self.device)
                xt, target = self.diffusion_forward(x0, t)
                pred = self(xt, cond, t, use_condition=(cond is not None))

                # 基础损失
                loss_noise = F.mse_loss(pred, target).mean()

                # ---- 时序结构损失（改进 ACF 匹配） ----
                # 从预测重建 x0，然后对比其时序结构
                sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
                sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)
                if self.prediction_type == 'v':
                    # x0 = α_t * xt - σ_t * v_θ
                    x0_pred = sqrt_alpha * xt - sqrt_one_minus_alpha * pred
                else:
                    # x0 = (xt - σ_t * ε_θ) / α_t
                    x0_pred = (xt - sqrt_one_minus_alpha * pred) / sqrt_alpha

                # 多尺度差分损失（捕获短中长程时序结构）
                # loss_temp = 0.0
                x0_detach = x0.detach()
                # for stride in [1, 2, 4]:
                #     diff_pred = x0_pred[:, stride:, :] - x0_pred[:, :-stride, :]
                #     diff_real = x0_detach[:, stride:, :] - x0_detach[:, :-stride, :]
                #     per_sample = F.mse_loss(diff_pred, diff_real, reduction='none').mean(dim=(1, 2))
                #     loss_temp = loss_temp + per_sample

                # # ACF损失（关键滞后匹配自相关结构）
                # x0_center = x0_pred - x0_pred.mean(dim=1, keepdim=True)
                # gt_center = x0_detach - x0_detach.mean(dim=1, keepdim=True)
                # var_pred = x0_center.pow(2).mean(dim=1, keepdim=True) + 1e-8
                # var_gt = gt_center.pow(2).mean(dim=1, keepdim=True) + 1e-8
                # acf_loss_val = 0.0
                # for lag in [1, 2, 3, 4, 8, 12, 24]:
                #     if lag < x0_pred.shape[1]:
                #         acf_pred = (x0_center[:, lag:, :] * x0_center[:, :-lag, :]).mean(dim=1) / var_pred.squeeze(1)
                #         acf_gt = (gt_center[:, lag:, :] * gt_center[:, :-lag, :]).mean(dim=1) / var_gt.squeeze(1)
                #         acf_loss_val = acf_loss_val + F.mse_loss(acf_pred, acf_gt)
                # acf_weight = float(getattr(opt, 'acf_loss_weight', 0.1))
                # # loss_temp = loss_temp + acf_weight * acf_loss_val

                # alpha_t 加权：大 t 的 x0_pred 不可靠，降低权重
                alpha_weight = sqrt_alpha.squeeze().detach()  # [B]
                alpha_weight = alpha_weight / (alpha_weight.mean() + 1e-6)
                # loss_temp = (loss_temp * alpha_weight).mean()

                # 总损失 = 噪声 MSE + temporal_loss_weight × 多尺度时序损失
                # temporal_weight = float(getattr(opt, 'temporal_loss_weight', 0.15))
                # loss = (loss_noise + temporal_weight * loss_temp) / accum_steps

                loss = loss_noise
                loss.backward()
                total_loss += loss.item() * accum_steps

                if (step + 1) % accum_steps == 0:
                    grad_clip_val = float(getattr(opt, 'grad_clip', 1.0))
                    torch.nn.utils.clip_grad_norm_(self.parameters(), grad_clip_val)
                    optimizer.step()
                    ema.update(self)  # 更新 EMA
                    optimizer.zero_grad()

            # # 刷净末尾不足accum_steps的梯度
            # if (step + 1) % accum_steps != 0:
            #     grad_clip_val = float(getattr(opt, 'grad_clip', 1.0))
            #     torch.nn.utils.clip_grad_norm_(self.parameters(), grad_clip_val)
            #     optimizer.step()
            #     optimizer.zero_grad()

            avg_loss = total_loss / len(dataloader)
            print(f"[Epoch {epoch+1}/{opt.epochs}] loss = {avg_loss:.6f}")
            current_lr = optimizer.param_groups[0]['lr']
            scheduler.step()

            improved = avg_loss < best_loss - 1e-4
            if improved:
                best_loss = avg_loss
                early_stop_counter = 0
                torch.save(self.state_dict(), os.path.join(ckpt_dir, "CTD_Mamba_best.pth"))
            else:
                early_stop_counter += 1

            with open(loss_log_path, 'a', newline='', encoding='utf-8-sig') as log_file:
                csv.writer(log_file).writerow([
                    epoch + 1,
                    f'{avg_loss:.10f}',
                    f'{current_lr:.12g}',
                    f'{best_loss:.10f}',
                    int(improved),
                    early_stop_counter,
                ])

            if early_stop_counter >= patience:
                print(f"[EarlyStop] 触发早停：连续 {patience} 个 epoch "f"没有超过最佳 loss。",flush=True)
                break

        print(f"[Train Log] 损失日志已保存至: {loss_log_path}")

    @torch.no_grad()
    def generation_ddim(self, num_samples=None, conditions=None, ddim_steps=None, eta=0.0,
                         kl_correction=True, kl_last_steps=200, kl_scale=0.3, track_kl=False):
        """
        DDIM采样（Denoising Diffusion Implicit Models）。
        eta=0 确定性采样（DDIM），eta=1 等价于 DDPM。
        支持自适应 KL 调度：kl_last_steps 从高噪声端计数，线性衰减至 0。
        """
        self.eval()

        if hasattr(self, 'ema'):
            self.ema.apply(self)

        try:
            return self._generation_ddim_core(
                num_samples, conditions, ddim_steps, eta,
                kl_correction, kl_last_steps, kl_scale, track_kl,
            )
        finally:
            if hasattr(self, 'ema'):
                self.ema.restore(self)

    def generation_ddpm(self, num_samples=None, conditions=None, kl_correction=False):
        """完整 DDPM 采样（1000 步，每步加噪声）。随机性可减少平坦序列。"""
        return self.generation_ddim(
            num_samples=num_samples, conditions=conditions,
            ddim_steps=None, eta=1.0,
            kl_correction=kl_correction, kl_last_steps=200, kl_scale=0.3,
        )

    def _generation_ddim_core(self, num_samples, conditions, ddim_steps, eta,
                               kl_correction, kl_last_steps, kl_scale, track_kl):
        """DDIM 采样核心逻辑（被 generation_ddim 包装，确保 EMA restore）"""
        device = self.device

        # 用于追踪 KL 轨迹
        kl_trajectory = []
        correction_trajectory = []
        kl_by_feature = []

        if num_samples is None:
            num_samples = self.real_train_tensor.shape[0]
        B, L, F = num_samples, self.seq_len, self.data_dim

        # ---------- 构造DDIM时间步序列 ----------
        total_steps = ddim_steps or self.T
        if total_steps > self.T:
            total_steps = self.T
        skip = self.T // total_steps
        ddim_ts = torch.arange(0, self.T, skip, dtype=torch.long, device=device)
        if len(ddim_ts) < total_steps:
            ddim_ts = torch.cat([ddim_ts, torch.tensor([self.T - 1], device=device)])
        ddim_ts = ddim_ts[:total_steps]

        # 从标准高斯噪声开始
        xt = torch.randn(B, L, F, device=device)

        # 处理条件
        if conditions is not None:
            conditions = conditions.to(device)
            if conditions.shape[0] < B:
                repeat_times = (B // conditions.shape[0]) + 1
                conditions = conditions.repeat(repeat_times, 1, 1)[:B]
            elif conditions.shape[0] > B:
                conditions = conditions[:B]

        # ---------- DDIM逆扩散循环 ----------
        for i in range(len(ddim_ts) - 1, -1, -1):
            t = ddim_ts[i]
            t_tensor = torch.full((B,), t, device=device, dtype=torch.long)

            # 模型预测（ε或v，取决于prediction_type）
            model_output = self(xt, conditions, t_tensor, use_condition=(conditions is not None))

            # 当前步的 α_t 和 σ_t
            alpha_t_cumprod = self.alphas_cumprod[t_tensor].view(-1, 1, 1)
            sqrt_alpha_t_cumprod = torch.sqrt(alpha_t_cumprod)
            sqrt_one_minus_alpha_cumprod = torch.sqrt(1.0 - alpha_t_cumprod)

            # 从模型输出推导 x0_pred 和 ε_θ
            if self.prediction_type == 'v':
                # v-prediction: v = α_t * ε - σ_t * x0
                # x0 = α_t * xt - σ_t * v
                # ε  = σ_t * xt + α_t * v
                x0_pred = sqrt_alpha_t_cumprod * xt - sqrt_one_minus_alpha_cumprod * model_output
                eps_theta = sqrt_one_minus_alpha_cumprod * xt + sqrt_alpha_t_cumprod * model_output
            else:
                # ε-prediction（默认）
                eps_theta = model_output
                x0_pred = (xt - sqrt_one_minus_alpha_cumprod * eps_theta) / sqrt_alpha_t_cumprod

            # ---- KL散度修正（自适应调度） ----
            # 高噪声阶段（i较大）：ε_θ 应接近 N(0,1)，可安全修正
            # 低噪声阶段（i较小）：ε_θ 偏离 N(0,1) 编码数据梯度，修正会破坏细节
            # kl_last_steps: 从高噪声端开始计算的修正步数
            # 两种模式：
            #   correct_x0=False（默认）: 修正 ε_θ 向 N(0,1)
            #   correct_x0=True: 修正 x0_pred 向真实数据分布 N(mu_true, std_true)
            if kl_correction:
                total_steps = len(ddim_ts) - 1
                if i > total_steps - kl_last_steps:
                    # 线性衰减：1.0 → 0.0 从高噪声到低噪声
                    step_in_window = i - (total_steps - kl_last_steps)
                    decay = step_in_window / kl_last_steps
                    current_kl_scale = kl_scale * decay

                    if getattr(self, 'correct_x0', False):
                        # ---- 修正 x0_pred 向真实数据分布 ----
                        mu_x0 = x0_pred.mean(dim=(0, 1), keepdim=True)
                        std_x0 = x0_pred.std(dim=(0, 1), keepdim=True) + 1e-8
                        mu_sq = (mu_x0 - self.mu_true) ** 2
                        var_ratio = std_x0 / (self.std_true + 1e-8)

                        # KL(N(mu_x0, var_x0) || N(mu_true, std_true))
                        kl_div = 0.5 * (var_ratio ** 2 + mu_sq / (self.std_true ** 2 + 1e-8) - 1.0 - torch.log(var_ratio ** 2 + 1e-8))
                        kl_div = torch.clamp(kl_div, min=0.0)

                        gamma = current_kl_scale * kl_div / (kl_div + 1.0)
                        correction = 1.0 - gamma

                        # 向真实数据分布 blending
                        x0_normalized = (x0_pred - mu_x0) / std_x0
                        x0_target = x0_normalized * self.std_true + self.mu_true
                        x0_pred = correction * x0_pred + gamma * x0_target

                        # 从修正后的 x0_pred 重推 eps_theta
                        eps_theta = (xt - sqrt_alpha_t_cumprod * x0_pred) / sqrt_one_minus_alpha_cumprod
                    else:
                        # ---- 修正 ε_θ 向 N(0,1)（原版KL修正） ----
                        mu_eps = eps_theta.mean(dim=(0, 1), keepdim=True)      # [1, 1, feature_dim]
                        std_eps = eps_theta.std(dim=(0, 1), keepdim=True) + 1e-8
                        mu_sq = mu_eps ** 2
                        var_eps = std_eps ** 2

                        # KL( N(mu_eps, var_eps) || N(0,1) )
                        kl_div = 0.5 * (var_eps + mu_sq - 1.0 - torch.log(var_eps))
                        kl_div = torch.clamp(kl_div, min=0.0)

                        gamma = current_kl_scale * kl_div / (kl_div + 1.0)     # [1, 1, feature_dim]
                        correction = 1.0 - gamma

                        # 向 N(0,1) 方向 blending
                        eps_normalized = (eps_theta - mu_eps) / std_eps
                        eps_theta = correction * eps_theta + gamma * eps_normalized
                        x0_pred = (xt - sqrt_one_minus_alpha_cumprod * eps_theta) / sqrt_alpha_t_cumprod

                    if track_kl:
                        mean_kl = kl_div.mean().item()
                        kl_trajectory.append(mean_kl)
                        mean_corr = correction.mean().item()
                        correction_trajectory.append(mean_corr)
                        kl_by_feature.append(kl_div.detach().cpu().numpy())

            if i > 0:
                t_prev = ddim_ts[i - 1]
                alpha_t_prev_cumprod = self.alphas_cumprod[t_prev].view(-1, 1, 1)

                # DDIM更新公式：x_{t-1} = √ᾱ_{t-1} * x0_pred + √(1-ᾱ_{t-1}) * ε_θ
                xt = torch.sqrt(alpha_t_prev_cumprod) * x0_pred + \
                     torch.sqrt(1.0 - alpha_t_prev_cumprod) * eps_theta

                if eta > 0:
                    sigma = eta * torch.sqrt((1 - alpha_t_prev_cumprod) / (1 - alpha_t_cumprod)) * \
                            torch.sqrt(1 - alpha_t_cumprod / alpha_t_prev_cumprod)
                    xt = xt + sigma.view(-1, 1, 1) * torch.randn_like(xt)
            else:
                xt = x0_pred

        xt = xt * self.std_true + self.mu_true
        xt = torch.clamp(xt, self.real_min, self.real_max)
        if track_kl:
            return xt.cpu(), kl_trajectory, correction_trajectory, kl_by_feature
        return xt.cpu()

    def _filter_flat_sequences(self, data, conditions, flat_std_thresh=None):
        """
        检测并重采样平坦序列。
        平坦序列：沿时间维度的标准差接近 0（所有时间步几乎相同值）。
        flat_std_thresh: 阈值（相对数据标准差），默认 data_std * 0.05
        """
        if flat_std_thresh is None:
            flat_std_thresh = self.std_true * 0.05
        flat_std_thresh = float(flat_std_thresh)

        data_np = data.cpu().numpy()
        # 每个样本沿时间维度的标准差
        sample_stds = data_np.std(axis=1)  # [B, F]
        if sample_stds.ndim == 1:
            sample_stds = sample_stds[:, None]
        flat_mask = (sample_stds < flat_std_thresh).any(axis=1)
        n_flat = flat_mask.sum()
        if n_flat == 0:
            return data

        print(f"[Filter] 检测到 {n_flat}/{data.shape[0]} 条平坦序列，重采样中...")
        max_retries = 3
        for attempt in range(max_retries):
            # 只重采样被标记为平坦的序列
            n_to_resample = flat_mask.sum().item()
            if n_to_resample == 0:
                break
            c = conditions[:n_to_resample] if conditions is not None else None
            new_samples = self._generation_ddim_core(
                num_samples=n_to_resample, conditions=c,
                ddim_steps=None, eta=0.0,
                kl_correction=True, kl_last_steps=100, kl_scale=0.5, track_kl=False,
            )
            # 检查新采样是否平坦
            new_np = new_samples.cpu().numpy()
            new_stds = new_np.std(axis=1)
            if new_stds.ndim == 1:
                new_stds = new_stds[:, None]
            still_flat = (new_stds < flat_std_thresh).any(axis=1)
            # 替换非平坦的新采样
            data_np[flat_mask] = new_np
            flat_mask[flat_mask.clone()] = torch.from_numpy(still_flat).bool()
            if attempt < max_retries - 1 and still_flat.any():
                print(f"  [Retry {attempt + 1}] 仍有 {still_flat.sum()} 条平坦")

        final_flat = flat_mask.sum().item()
        if final_flat > 0:
            print(f"  [Warning] {final_flat} 条序列重采样后仍平坦（阈值={flat_std_thresh:.6f}）")
        else:
            print(f"  [OK] 所有平坦序列已重采样完成")
        return torch.from_numpy(data_np)

    def sample_condition(self, num_samples):
        """从条件VAE先验采样生成条件"""
        self.condition_vae.eval()
        z = torch.randn(num_samples, self.condition_vae.latent_dim, device=self.device)
        return self.condition_vae.decode(z).cpu()

    def save_data(self, conditions=None):
        """保存生成的数据（使用 DDIM + KL 修正）"""
        save_dir = getattr(self.opt, 'generated_data_dir', './output')
        os.makedirs(save_dir, exist_ok=True)
        data_name = getattr(self.opt, 'data_name', 'etth1')
        path = os.path.join(save_dir, f"{data_name}.npy")

        all_data = []
        for i in range(3):
            batch_data = self.generation_ddim(
                conditions=conditions, kl_correction=True,
                kl_last_steps=200, kl_scale=0.3,
            )
            all_data.append(batch_data.numpy())

        final_data = np.concatenate(all_data, axis=0)
        np.save(path, final_data)
        print(f"Generated data saved to {path}")
        return final_data
