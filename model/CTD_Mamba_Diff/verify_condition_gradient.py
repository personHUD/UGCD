# -*- coding: utf-8 -*-
"""
验证：冻结 DDIM 模型 + 可微分生成 → 条件梯度的有效性
=========================================================
核心问题：
  固定参数的 DDIM 做生成时，生成数据能否对输入条件求得有效梯度？

关键障碍：
  1. generation_ddim() 上有 @torch.no_grad() 装饰器 → 阻断梯度
  2. forward() 中 VAE 路径有 `with torch.no_grad()` → 阻断梯度
  3. 1000 步 DDIM 显存爆炸 → 需减少步数

解决方案：
  A) 绕过 @torch.no_grad() — 自己写可微分的 ddim_sample 循环
  B) 绕过 VAE 的 torch.no_grad() — 临时切换到 direct_cond_proj 路径
  C) 少量步数测试 — 用 10~20 步 DDIM

预期：
  - 条件 requires_grad=True, 模型全部冻结 (requires_grad=False)
  - 梯度应能穿过冻结层流回条件（冻结层不更新 .grad 但允许梯度穿过）
  - conditions.grad 应为有效非零张量
"""
from __future__ import absolute_import, division, print_function
import warnings
warnings.filterwarnings("ignore")

import os
import sys

_RUN_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(os.path.dirname(_RUN_DIR))
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)
if _RUN_DIR not in sys.path:
    sys.path.insert(0, _RUN_DIR)

import torch
import torch.nn.functional as F
import numpy as np
from lib.config_loader import ConfigLoader
from modules.model import CTD_Mamba_Diff

# ===================== 配置 =====================
CKPT_PATH = os.path.join(_RUN_DIR, "output", "etth1", "checkpoint", "CTD_Mamba_best.pth")
CONFIG_PATH = os.path.join(_RUN_DIR, "config", "etth1.conf")
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DDIM_TEST_STEPS = 20  # 测试用少量步数，避免 OOM

SEP = "=" * 70
SUB = "-" * 70


def ddim_sample_differentiable(model, conditions, ddim_steps=20, eta=0.0):
    """
    可微分的 DDIM 采样（手动实现，不含 @torch.no_grad()）。
    
    与 _generation_ddim_core 逻辑一致，但：
    - 去掉 KL correction（简化梯度路径）
    - 去掉 EMA 切换
    - 保留完整梯度图
    """
    device = model.device
    B = conditions.shape[0]
    L = model.seq_len
    F = model.data_dim

    # 构造 DDIM 时间步
    T = model.T
    skip = T // ddim_steps
    ddim_ts = torch.arange(0, T, skip, dtype=torch.long, device=device)
    if len(ddim_ts) < ddim_steps:
        ddim_ts = torch.cat([ddim_ts, torch.tensor([T - 1], device=device)])
    ddim_ts = ddim_ts[:ddim_steps]

    # 从标准高斯噪声开始
    xt = torch.randn(B, L, F, device=device)

    # DDIM 逆扩散
    for i in range(len(ddim_ts) - 1, -1, -1):
        t = ddim_ts[i]
        t_tensor = torch.full((B,), t, device=device, dtype=torch.long)

        # 模型预测
        model_output = model(xt, conditions, t_tensor, use_condition=True)

        # 扩散参数
        alpha_t = model.alphas_cumprod[t_tensor].view(-1, 1, 1)
        sqrt_alpha_t = torch.sqrt(alpha_t)
        sqrt_one_minus_alpha_t = torch.sqrt(1.0 - alpha_t)

        # 从预测重建 x0 和 epsilon
        if model.prediction_type == 'v':
            x0_pred = sqrt_alpha_t * xt - sqrt_one_minus_alpha_t * model_output
            eps_theta = sqrt_one_minus_alpha_t * xt + sqrt_alpha_t * model_output
        else:
            eps_theta = model_output
            x0_pred = (xt - sqrt_one_minus_alpha_t * eps_theta) / sqrt_alpha_t

        if i > 0:
            t_prev = ddim_ts[i - 1]
            alpha_prev = model.alphas_cumprod[t_prev].view(-1, 1, 1)
            xt = torch.sqrt(alpha_prev) * x0_pred + torch.sqrt(1.0 - alpha_prev) * eps_theta
            if eta > 0:
                sigma = eta * torch.sqrt((1 - alpha_prev) / (1 - alpha_t)) * \
                        torch.sqrt(1 - alpha_t / alpha_prev)
                xt = xt + sigma.view(-1, 1, 1) * torch.randn_like(xt)
        else:
            xt = x0_pred

    # 反归一化
    xt = xt * model.std_true + model.mu_true
    return xt


# ===================== 主验证 =====================
def main():
    print(SEP)
    print("  DDIM 可微分生成 → 条件梯度有效性验证")
    print(SEP)
    print(f"  Device        : {DEVICE}")
    print(f"  Checkpoint    : {CKPT_PATH}")
    print(f"  DDIM steps    : {DDIM_TEST_STEPS}")
    print(f"  Checkpoint OK : {os.path.exists(CKPT_PATH)}")

    # ---- Step 0: 加载配置 & 模型 ----
    print(f"\n{SUB}")
    print("[Step 0] 加载模型 & checkpoint")
    opt = ConfigLoader(CONFIG_PATH)
    print(f"  Dataset: {opt.data_name}, seq_len={opt.seq_len}, dim={opt.data_dim}")

    dummy_data = np.random.randn(100, opt.seq_len, opt.data_dim).astype(np.float32)
    model = CTD_Mamba_Diff(opt, dummy_data)
    model.to(DEVICE)

    state_dict = torch.load(CKPT_PATH, map_location=DEVICE)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"  Missing keys: {len(missing)}, Unexpected: {len(unexpected)}")
    model.eval()

    # ---- Step 1: 冻结全部模型参数 ----
    print(f"\n{SUB}")
    print("[Step 1] 冻结所有模型参数 (DDIM 噪声预测器固定)")
    for p in model.parameters():
        p.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  可训练: {trainable:,} / {total:,}")
    assert trainable == 0, "冻结失败!"
    print("  ✅ 全部冻结完成")

    # ---- Step 2: 绕过 VAE 的 torch.no_grad() ----
    print(f"\n{SUB}")
    print("[Step 2] 绕过 VAE 的 torch.no_grad() 阻断")
    print("  原因: forward() 中 VAE 路径有 with torch.no_grad()")
    print("  方案: 临时关闭 vae_loaded，添加可微分的 direct_cond_proj")

    # 保存原始状态
    original_vae_loaded = model.vae_loaded

    # 添加 direct_cond_proj（如果不存在）
    if not hasattr(model, 'direct_cond_proj'):
        model.direct_cond_proj = torch.nn.Linear(
            opt.condition_dim, opt.embedding_dim
        ).to(DEVICE)
        # 用 condition_fusion 的第一层权重初始化（近似）
        with torch.no_grad():
            # 简单 Xavier 初始化
            torch.nn.init.xavier_uniform_(model.direct_cond_proj.weight)
            torch.nn.init.zeros_(model.direct_cond_proj.bias)
        print("  ✅ 新建 direct_cond_proj 层 (Xavier init)")

    # 切换到 direct_cond_proj 路径（不使用 VAE → 无 torch.no_grad()）
    model.vae_loaded = False
    # direct_cond_proj 也要冻结
    for p in model.direct_cond_proj.parameters():
        p.requires_grad = False
    print("  ✅ 切换到 direct_cond_proj 路径（可微分）")

    # ---- Step 3: 可微分 DDIM 生成 + backward ----
    print(f"\n{SUB}")
    print("[Step 3] 可微分 DDIM 生成 ({DDIM_TEST_STEPS} 步) → backward")

    B = 4  # 小 batch 避免 OOM
    L = opt.seq_len
    cond_dim = opt.condition_dim

    # 条件 requires_grad=True → 这是我们要验证梯度的目标
    conditions = torch.randn(B, L, cond_dim, device=DEVICE, requires_grad=True)
    print(f"  conditions.shape={tuple(conditions.shape)}, requires_grad=True")

    # 可微分 DDIM 采样
    generated = ddim_sample_differentiable(model, conditions, ddim_steps=DDIM_TEST_STEPS)
    print(f"  generated.shape={tuple(generated.shape)}")
    print(f"  generated 范围: [{generated.min().item():.4f}, {generated.max().item():.4f}]")

    # 检查计算图连通性
    has_grad_fn = generated.grad_fn is not None
    print(f"  generated.grad_fn={'存在 ✅' if has_grad_fn else 'None ❌ (计算图断开)'}")

    if not has_grad_fn:
        print("\n  ❌ 生成结果没有 grad_fn，梯度完全无法回传！")
        print("  可能原因: forward() 中有 torch.no_grad() 或 .detach() 未完全绕过")
        model.vae_loaded = original_vae_loaded
        return False

    # 构造损失：鼓励生成序列的前半段平均值高、后半段低
    mid = L // 2
    loss = generated[:, :mid, :].mean() - generated[:, mid:, :].mean()
    print(f"  构造损失: loss = mean(first_half) - mean(second_half) = {loss.item():.6f}")

    # 反向传播
    try:
        loss.backward()
        print("  backward() 完成 ✅")
    except RuntimeError as e:
        print(f"  backward() 失败 ❌: {e}")
        model.vae_loaded = original_vae_loaded
        return False

    # ---- Step 4: 检查条件梯度 ----
    print(f"\n{SUB}")
    print("[Step 4] 检查 conditions.grad")

    cond_grad = conditions.grad
    if cond_grad is None:
        print("  ❌ conditions.grad is None — 梯度未回传到条件!")
        model.vae_loaded = original_vae_loaded
        return False

    print(f"  conditions.grad.shape  = {tuple(cond_grad.shape)}")
    print(f"  conditions.grad 统计:")
    print(f"    min    = {cond_grad.min().item():.8f}")
    print(f"    max    = {cond_grad.max().item():.8f}")
    print(f"    mean   = {cond_grad.mean().item():.8f}")
    print(f"    std    = {cond_grad.std().item():.8f}")
    print(f"    |mean| = {cond_grad.abs().mean().item():.8f}")

    # 验证梯度有效性
    grad_valid = True
    checks = []

    # 检查1: 梯度非零
    if cond_grad.abs().max() < 1e-9:
        checks.append(("梯度几乎为零", False))
        grad_valid = False
    else:
        checks.append(("梯度有非零值", True))

    # 检查2: 梯度无 NaN/Inf
    if torch.isnan(cond_grad).any():
        checks.append(("梯度包含 NaN", False))
        grad_valid = False
    elif torch.isinf(cond_grad).any():
        checks.append(("梯度包含 Inf", False))
        grad_valid = False
    else:
        checks.append(("梯度无 NaN/Inf", True))

    # 检查3: 梯度在不同样本/时间步上是否不同（不是常量梯度）
    grad_std = cond_grad.std().item()
    if grad_std < 1e-9:
        checks.append((f"梯度是常量 (std={grad_std:.2e})", False))
        grad_valid = False
    else:
        checks.append((f"梯度有变化 (std={grad_std:.6f})", True))

    # 检查4: 梯度在不同条件维度上不同
    grad_per_dim = cond_grad.abs().mean(dim=(0, 1))  # [cond_dim]
    dim_std = grad_per_dim.std().item()
    if dim_std < 1e-9:
        checks.append((f"各条件维度的梯度均值相同 (std={dim_std:.2e})", False))
        grad_valid = False
    else:
        checks.append((f"各条件维度梯度不同 (dim_std={dim_std:.6f})", True))

    for desc, ok in checks:
        status = "✅" if ok else "❌"
        print(f"  {status} {desc}")

    # ---- Step 5: 额外验证 —— VAE 路径（预期阻断） ----
    print(f"\n{SUB}")
    print("[Step 5] 对照验证: VAE 路径（预期梯度被阻断）")

    model.vae_loaded = True
    model.zero_grad(set_to_none=True)

    cond2 = torch.randn(B, L, cond_dim, device=DEVICE, requires_grad=True)
    gen2 = ddim_sample_differentiable(model, cond2, ddim_steps=DDIM_TEST_STEPS)

    vae_blocked = gen2.grad_fn is None
    if vae_blocked:
        print("  ✅ VAE 路径: generated.grad_fn=None — torch.no_grad() 成功阻断")
    else:
        print("  ⚠ VAE 路径: generated.grad_fn 存在 — torch.no_grad() 未生效?")
        # 尝试 backward
        loss2 = gen2.mean()
        loss2.backward()
        if cond2.grad is not None:
            print(f"     conditions.grad 存在 (norm={cond2.grad.norm().item():.6f})")
        else:
            print("     conditions.grad=None")

    # ---- Step 6: 恢复 & 总结 ----
    model.vae_loaded = original_vae_loaded

    print(f"\n{SEP}")
    print("  验证总结")
    print(SEP)
    if grad_valid:
        print("  ✅ 核心测试通过!")
        print("   - 固定参数的 DDIM 生成对输入条件可求得有效梯度")
        print("   - 需绕过 VAE 的 torch.no_grad()（使用 direct_cond_proj）")
        print("   - 梯度有效、有变化、无 NaN/Inf")
        print("   - 可用于: 条件优化 / RL 策略梯度 / 对抗样本生成")
    else:
        print("  ❌ 测试未通过，详见上述输出")

    print(f"\n  注意事项:")
    print(f"  1. 测试使用 {DDIM_TEST_STEPS} 步 DDIM（生产环境 1000 步需注意显存）")
    print(f"  2. 直接使用 direct_cond_proj 绕过 VAE 会降低条件编码质量")
    print(f"  3. 如需高质量 + 可微分: 可解冻 VAE 联合训练，或使用 straight-through estimator")

    return grad_valid


if __name__ == "__main__":
    main()
