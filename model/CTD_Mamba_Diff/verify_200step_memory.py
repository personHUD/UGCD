# -*- coding: utf-8 -*-
"""
200 步 DDIM 可微分生成 —— 显存占用实测
===========================================
对比：
  A) 纯推理模式 (@torch.no_grad()) — 不保存中间激活
  B) 可微分模式 (保留梯度图)   — 保存 200 步所有中间激活
  
还会测试梯度检查点 (checkpoint) 作为省显存方案。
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

CKPT_PATH = os.path.join(_RUN_DIR, "output", "etth1", "checkpoint", "CTD_Mamba_best.pth")
CONFIG_PATH = os.path.join(_RUN_DIR, "config", "etth1.conf")
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

SEP = "=" * 70
SUB = "-" * 70


# ===================== 显存工具 =====================
def get_gpu_memory():
    """返回 (allocated_MB, reserved_MB, max_allocated_MB)"""
    if not torch.cuda.is_available():
        return 0, 0, 0
    return (
        torch.cuda.memory_allocated() / 1024**2,
        torch.cuda.memory_reserved() / 1024**2,
        torch.cuda.max_memory_allocated() / 1024**2,
    )


def reset_memory_stats():
    """重置 CUDA 显存统计（不清空实际分配）"""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def fmt_mem(mb):
    if mb < 1024:
        return f"{mb:.1f} MB"
    return f"{mb/1024:.2f} GB"


# ===================== 可微分 DDIM（同前） =====================
def ddim_sample_differentiable(model, conditions, ddim_steps, eta=0.0):
    device = model.device
    B = conditions.shape[0]
    L, F = model.seq_len, model.data_dim
    T = model.T

    skip = T // ddim_steps
    ddim_ts = torch.arange(0, T, skip, dtype=torch.long, device=device)
    if len(ddim_ts) < ddim_steps:
        ddim_ts = torch.cat([ddim_ts, torch.tensor([T - 1], device=device)])
    ddim_ts = ddim_ts[:ddim_steps]

    xt = torch.randn(B, L, F, device=device)
    for i in range(len(ddim_ts) - 1, -1, -1):
        t = ddim_ts[i]
        t_tensor = torch.full((B,), t, device=device, dtype=torch.long)
        model_output = model(xt, conditions, t_tensor, use_condition=True)
        alpha_t = model.alphas_cumprod[t_tensor].view(-1, 1, 1)
        sqrt_alpha_t = torch.sqrt(alpha_t)
        sqrt_one_minus_alpha_t = torch.sqrt(1.0 - alpha_t)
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
    return xt * model.std_true + model.mu_true


# ===================== 带 checkpoint 的可微分 DDIM =====================
def ddim_sample_checkpointed(model, conditions, ddim_steps, eta=0.0):
    """
    使用 torch.utils.checkpoint 对每个 DDIM 步做检查点，
    不在前向时保存每步中间激活，反向时重新计算。
    """
    from torch.utils.checkpoint import checkpoint as ckpt

    device = model.device
    B = conditions.shape[0]
    L, F = model.seq_len, model.data_dim
    T = model.T

    skip = T // ddim_steps
    ddim_ts = torch.arange(0, T, skip, dtype=torch.long, device=device)
    if len(ddim_ts) < ddim_steps:
        ddim_ts = torch.cat([ddim_ts, torch.tensor([T - 1], device=device)])
    ddim_ts = ddim_ts[:ddim_steps]

    xt = torch.randn(B, L, F, device=device)
    for i in range(len(ddim_ts) - 1, -1, -1):
        t = ddim_ts[i]
        t_tensor = torch.full((B,), t, device=device, dtype=torch.long)

        def _step(_xt, _cond, _t):
            model_output = model(_xt, _cond, _t, use_condition=True)
            alpha_t_val = model.alphas_cumprod[_t[0]].view(-1, 1, 1)
            sqrt_alpha_t = torch.sqrt(alpha_t_val)
            sqrt_one_minus_alpha_t = torch.sqrt(1.0 - alpha_t_val)
            if model.prediction_type == 'v':
                x0_p = sqrt_alpha_t * _xt - sqrt_one_minus_alpha_t * model_output
                eps_t = sqrt_one_minus_alpha_t * _xt + sqrt_alpha_t * model_output
            else:
                eps_t = model_output
                x0_p = (_xt - sqrt_one_minus_alpha_t * eps_t) / sqrt_alpha_t
            return x0_p, eps_t

        # checkpoint: 不保存中间激活，反向时重算
        x0_pred, eps_theta = ckpt(_step, xt, conditions, t_tensor, use_reentrant=False)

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
    return xt * model.std_true + model.mu_true


# ===================== 主测试 =====================
def main():
    print(SEP)
    print("  200 步 DDIM 可微分生成 — 显存占用对比")
    print(SEP)

    # ---- 加载模型 ----
    opt = ConfigLoader(CONFIG_PATH)
    dummy_data = np.random.randn(100, opt.seq_len, opt.data_dim).astype(np.float32)
    model = CTD_Mamba_Diff(opt, dummy_data).to(DEVICE)
    state_dict = torch.load(CKPT_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict, strict=False)
    model.eval()

    # 冻结全部模型参数
    for p in model.parameters():
        p.requires_grad = False

    # 切换到 direct_cond_proj 路径
    if not hasattr(model, 'direct_cond_proj'):
        model.direct_cond_proj = torch.nn.Linear(opt.condition_dim, opt.embedding_dim).to(DEVICE)
        torch.nn.init.xavier_uniform_(model.direct_cond_proj.weight)
        torch.nn.init.zeros_(model.direct_cond_proj.bias)
    for p in model.direct_cond_proj.parameters():
        p.requires_grad = False
    model.vae_loaded = False

    total_params_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**2
    print(f"\n  模型参数量: {total_params_mb:.1f} MB")
    print(f"  DDIM 步数: 200")
    print(f"  seq_len={opt.seq_len}, data_dim={opt.data_dim}, cond_dim={opt.condition_dim}")

    results = {}

    for batch_size in [1, 2, 4, 8]:
        print(f"\n{SUB}")
        print(f"  Batch Size = {batch_size}")
        print(SUB)

        B, L = batch_size, opt.seq_len
        cond_dim = opt.condition_dim

        # ============ 模式 A: 纯推理 (no_grad) ============
        reset_memory_stats()
        conditions_a = torch.randn(B, L, cond_dim, device=DEVICE)

        with torch.no_grad():
            gen_a = ddim_sample_differentiable(model, conditions_a, ddim_steps=200)
            if gen_a.is_cuda:
                torch.cuda.synchronize()

        mem_a_alloc, mem_a_reserved, mem_a_peak = get_gpu_memory()
        del gen_a
        torch.cuda.empty_cache()

        print(f"  [A] 纯推理 (no_grad):")
        print(f"      峰值显存: {fmt_mem(mem_a_peak)} | 当前分配: {fmt_mem(mem_a_alloc)}")

        # ============ 模式 B: 可微分 (保留梯度图) ============
        reset_memory_stats()
        conditions_b = torch.randn(B, L, cond_dim, device=DEVICE, requires_grad=True)

        gen_b = ddim_sample_differentiable(model, conditions_b, ddim_steps=200)
        loss_b = gen_b.mean()
        try:
            loss_b.backward()
            if gen_b.is_cuda:
                torch.cuda.synchronize()
        except RuntimeError as e:
            print(f"       ❌ backward 失败: {e}")
            results[f"B={batch_size}"] = {"inference": mem_a_peak, "grad": "OOM", "checkpoint": "N/A"}
            del conditions_b, gen_b
            torch.cuda.empty_cache()
            continue

        mem_b_alloc, mem_b_reserved, mem_b_peak = get_gpu_memory()

        grad_norm = conditions_b.grad.norm().item() if conditions_b.grad is not None else 0
        print(f"  [B] 可微分 (保留梯度图):")
        print(f"      峰值显存: {fmt_mem(mem_b_peak)} | 当前分配: {fmt_mem(mem_b_alloc)}")
        print(f"      conditions.grad norm = {grad_norm:.6f}")
        ratio = mem_b_peak / mem_a_peak if mem_a_peak > 0 else float('inf')
        print(f"      vs 纯推理: {ratio:.1f}x 显存")

        del conditions_b, gen_b
        torch.cuda.empty_cache()

        # ============ 模式 C: checkpoint 省显存 ============
        reset_memory_stats()
        conditions_c = torch.randn(B, L, cond_dim, device=DEVICE, requires_grad=True)

        gen_c = ddim_sample_checkpointed(model, conditions_c, ddim_steps=200)
        loss_c = gen_c.mean()
        try:
            loss_c.backward()
            if gen_c.is_cuda:
                torch.cuda.synchronize()
        except RuntimeError as e:
            print(f"  [C] Checkpoint: ❌ backward 失败: {e}")
            del conditions_c, gen_c
            torch.cuda.empty_cache()
            continue

        mem_c_alloc, mem_c_reserved, mem_c_peak = get_gpu_memory()
        grad_norm_c = conditions_c.grad.norm().item() if conditions_c.grad is not None else 0
        print(f"  [C] Checkpoint (重算省显存):")
        print(f"      峰值显存: {fmt_mem(mem_c_peak)} | 当前分配: {fmt_mem(mem_c_alloc)}")
        print(f"      conditions.grad norm = {grad_norm_c:.6f}")
        ratio_c = mem_c_peak / mem_b_peak if mem_b_peak > 0 else float('inf')
        ratio_c_inf = mem_c_peak / mem_a_peak if mem_a_peak > 0 else float('inf')
        print(f"      vs 可微分: {ratio_c:.1f}x | vs 纯推理: {ratio_c_inf:.1f}x")

        results[f"B={batch_size}"] = {
            "inference": mem_a_peak,
            "grad": mem_b_peak,
            "checkpoint": mem_c_peak,
        }

        del conditions_c, gen_c
        torch.cuda.empty_cache()

    # ==================== 汇总 ====================
    print(f"\n{SEP}")
    print("  显存占用汇总 (峰值, MB)")
    print(SEP)
    print(f"  {'Batch':<10} {'纯推理':>10} {'可微分':>10} {'Checkpoint':>12} {'Grad/Inf':>10} {'CKPT/Inf':>10}")
    print(f"  {'-'*10} {'-'*10} {'-'*10} {'-'*12} {'-'*10} {'-'*10}")
    for label, r in results.items():
        inf = r["inference"]
        grad = r["grad"] if isinstance(r["grad"], (int, float)) else 0
        ckpt = r["checkpoint"] if isinstance(r["checkpoint"], (int, float)) else 0
        g_ratio = f"{grad/inf:.1f}x" if inf > 0 and grad > 0 else "OOM"
        c_ratio = f"{ckpt/inf:.1f}x" if inf > 0 and ckpt > 0 else "N/A"
        print(f"  {label:<10} {fmt_mem(inf):>10} {fmt_mem(grad):>10} {fmt_mem(ckpt):>12} {g_ratio:>10} {c_ratio:>10}")

    print(f"\n  💡 建议:")
    print(f"     - 若 batch=1 可微分显存可接受 → 直接使用")
    print(f"     - 若需要大 batch → 使用 checkpoint 模式 (时间换空间)")
    print(f"     - 若纯推理 → 显存最小, 但无法求条件梯度")
    print(f"     - 也可考虑用减小 DDIM 步数 (100→50 步) + 增大 batch")


if __name__ == "__main__":
    main()
