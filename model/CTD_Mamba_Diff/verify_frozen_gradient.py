# -*- coding: utf-8 -*-
 """
验证训练好的 DDIM 模型冻结后能否反向传播梯度
===================================================
检查项：
  1. 加载 checkpoint 后所有参数是否正常
  2. 冻结 (requires_grad=False) 后梯度是否被阻断
  3. 部分解冻后梯度是否只流向解冻的参数
  4. forward 能否正常执行
  5. loss.backward() 行为是否符合预期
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

print("=" * 70)
print("  CTD_Mamba_Diff 冻结梯度回传验证")
print("=" * 70)
print(f"  Device       : {DEVICE}")
print(f"  Checkpoint   : {CKPT_PATH}")
print(f"  Config       : {CONFIG_PATH}")
print(f"  Checkpoint exists: {os.path.exists(CKPT_PATH)}")
print("-" * 70)


# ===================== 工具函数 =====================
def count_params(model, trainable_only=True):
    """统计参数量"""
    return sum(p.numel() for p in model.parameters() if (not trainable_only or p.requires_grad))


def param_status_summary(model):
    """汇总参数冻结状态"""
    total = sum(1 for _ in model.parameters())
    trainable = sum(1 for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    return {
        "total": total, "trainable": trainable, "frozen": frozen,
        "total_params": total_params, "trainable_params": trainable_params,
        "frozen_params": frozen_params,
    }


def freeze_all(model):
    """冻结所有参数"""
    for p in model.parameters():
        p.requires_grad = False


def check_grad_flow(model, step_name="", verbose=True):
    """
    检查模型当前各模块的梯度流情况
    返回: {module_name: bool}  是否有梯度流过
    """
    result = {}
    for name, param in model.named_parameters():
        has_grad = param.grad is not None and param.grad.abs().sum() > 0
        result[name] = has_grad
        if verbose and has_grad:
            print(f"  ✓ grad flows → {name}  (shape={tuple(param.shape)}, norm={param.grad.norm().item():.6f})")
    return result


def check_grad_none_after_loss(model):
    """
    检查 requires_grad=False 的参数在 backward 后 grad 是否为 None。
    这是验证"冻结阻断梯度"的核心测试。
    返回: (passed, num_frozen_with_grad, details)
    """
    passed = True
    violations = []
    for name, param in model.named_parameters():
        if not param.requires_grad and param.grad is not None:
            passed = False
            violations.append((name, param.grad.norm().item()))
    return passed, violations


# ===================== 主验证流程 =====================
def main():
    # ---- Step 0: 加载配置 ----
    print("\n[Step 0] 加载配置...")
    opt = ConfigLoader(CONFIG_PATH)
    print(f"  Dataset : {opt.data_name}")
    print(f"  seq_len : {opt.seq_len}, data_dim: {opt.data_dim}")

    # ---- Step 1: 初始化模型并加载 checkpoint ----
    print("\n[Step 1] 初始化模型 & 加载 checkpoint...")
    # 用随机数据初始化模型（形状需匹配）
    dummy_data = np.random.randn(100, opt.seq_len, opt.data_dim).astype(np.float32)
    model = CTD_Mamba_Diff(opt, dummy_data)
    model.to(DEVICE)

    # 加载权重
    if not os.path.exists(CKPT_PATH):
        print(f"\n  ❌ 检查点文件不存在: {CKPT_PATH}")
        print("  跳过验证（请先训练模型）")
        return

    state_dict = torch.load(CKPT_PATH, map_location=DEVICE)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  ⚠ Missing keys: {len(missing)}")
    if unexpected:
        print(f"  ⚠ Unexpected keys: {len(unexpected)}")
    if not missing and not unexpected:
        print("  ✅ 权重加载完全匹配")

    model.eval()

    # 初始参数状态
    status = param_status_summary(model)
    print(f"\n  加载后参数状态:")
    print(f"    总参数数: {status['total_params']:,}")
    print(f"    可训练:   {status['trainable_params']:,}")
    print(f"    冻结:     {status['frozen_params']:,}")

    # ---- Step 2: 冻结模型 ----
    print("\n[Step 2] 冻结所有参数 (requires_grad=False)...")
    freeze_all(model)
    status = param_status_summary(model)
    print(f"  冻结后:")
    print(f"    可训练参数: {status['trainable_params']:,}")
    print(f"    冻结参数:   {status['frozen_params']:,}")
    assert status['trainable_params'] == 0, "冻结后不应有可训练参数!"
    print("  ✅ 所有参数已成功冻结")

    # ---- Step 3: 构造输入，执行 forward + backward ----
    print("\n[Step 3] 构造输入，执行 forward + loss.backward()...")
    batch_size, seq_len, data_dim = 8, opt.seq_len, opt.data_dim

    x = torch.randn(batch_size, seq_len, data_dim, device=DEVICE, requires_grad=False)
    t = torch.randint(1, model.T + 1, (batch_size,), device=DEVICE)
    # 构造条件
    conditions = torch.randn(batch_size, seq_len, opt.condition_dim, device=DEVICE, requires_grad=False)

    # 前向传播
    with torch.enable_grad():
        pred = model(x, conditions, t, use_condition=True)
        loss = F.mse_loss(pred, torch.zeros_like(pred))
        print(f"  Forward 完成, 预测 shape={tuple(pred.shape)}, loss={loss.item():.6f}")

        # 检查 loss 是否有 grad_fn（即计算图是否可追踪）
        has_grad_fn = hasattr(loss, 'grad_fn') and loss.grad_fn is not None
        print(f"  loss.requires_grad={loss.requires_grad}, loss.grad_fn={'存在' if has_grad_fn else 'None (被阻断)'}")

        # 反向传播
        backward_blocked = False
        try:
            loss.backward()
            print("  backward() 完成（异常：有参数仍有梯度路径！）")
        except RuntimeError as e:
            if "does not require grad" in str(e):
                backward_blocked = True
                print(f"  backward() 被阻断: 'does not require grad and does not have a grad_fn'")
                print("  → 这是预期行为：所有参数冻结后计算图无法追踪梯度")
            else:
                raise

    # ---- Step 4: 验证冻结的梯度 ----
    print("\n[Step 4] 验证冻结参数梯度 =========================================")

    passed_step4 = False

    if backward_blocked:
        # backward 直接报错 = 梯度完全阻断，这是最高级别的"冻结成功"
        print("  ✅ 核心测试通过: backward() 直接抛出 grad_fn 缺失错误")
        print("  → 计算图中没有任何 require_grad=True 的叶子节点")
        print("  → 梯度回传在源头就被阻断，不会浪费任何计算资源")
        passed_step4 = True
    else:
        # 如果 backward 成功执行了，再检查梯度
        passed, violations = check_grad_none_after_loss(model)
        if passed:
            print("  ✅ 核心测试通过: 所有冻结参数的 .grad 均为 None")
            passed_step4 = True
        else:
            print(f"  ❌ 核心测试失败: {len(violations)} 个冻结参数仍有梯度!")
            for name, norm in violations[:5]:
                print(f"     ! {name}: grad_norm={norm:.6f}")

        grad_flow = check_grad_flow(model, verbose=False)
        params_with_grad = [k for k, v in grad_flow.items() if v]
        if params_with_grad:
            print(f"  ⚠ 有 {len(params_with_grad)} 个参数收到了梯度（但 requires_grad=False）:")
            for p in params_with_grad[:5]:
                print(f"     ! {p}")
        else:
            print("  ✅ 没有参数收到梯度 → 梯度回传已被完全阻断")

    # ---- Step 5: 部分解冻测试 ----
    print("\n[Step 5] 部分解冻测试 (只解冻 noise_predictor) ====================")
    # 清空可能的残留梯度
    model.zero_grad(set_to_none=True)

    # 只解冻 noise_predictor
    for name, param in model.named_parameters():
        if name.startswith("noise_predictor"):
            param.requires_grad = True

    status = param_status_summary(model)
    print(f"  解冻 noise_predictor 后:")
    print(f"    可训练参数: {status['trainable_params']:,}")
    print(f"    冻结参数:   {status['frozen_params']:,}")

    # 再次 forward + backward
    x2 = torch.randn(batch_size, seq_len, data_dim, device=DEVICE)
    t2 = torch.randint(1, model.T + 1, (batch_size,), device=DEVICE)
    cond2 = torch.randn(batch_size, seq_len, opt.condition_dim, device=DEVICE)

    with torch.enable_grad():
        pred2 = model(x2, cond2, t2, use_condition=True)
        loss2 = F.mse_loss(pred2, torch.zeros_like(pred2))
        loss2.backward()

    # 验证：noise_predictor 参数应有梯度，其余不应有
    noise_pred_has_grad = 0
    noise_pred_no_grad = 0
    other_has_grad = 0
    other_no_grad = 0

    for name, param in model.named_parameters():
        has_grad = param.grad is not None and param.grad.abs().sum() > 0
        if name.startswith("noise_predictor"):
            if has_grad:
                noise_pred_has_grad += 1
            else:
                noise_pred_no_grad += 1
        else:
            if has_grad:
                other_has_grad += 1
            else:
                other_no_grad += 1

    print(f"  noise_predictor: {noise_pred_has_grad} 有梯度, {noise_pred_no_grad} 无梯度")
    print(f"  其他模块:        {other_has_grad} 有梯度, {other_no_grad} 无梯度")

    if noise_pred_has_grad > 0 and other_has_grad == 0:
        print("  ✅ 部分解冻测试通过: 只有 noise_predictor 收到梯度")
    elif noise_pred_has_grad == 0:
        print("  ❌ 部分解冻测试失败: noise_predictor 没有收到梯度!")
    else:
        print(f"  ❌ 部分解冻测试失败: {other_has_grad} 个非目标参数收到了梯度!")

    # ---- Step 6: summary ----
    print("\n" + "=" * 70)
    print("  验证总结")
    print("=" * 70)
    all_passed = passed_step4 and noise_pred_has_grad > 0 and other_has_grad == 0
    if all_passed:
        print("  ✅ 全部测试通过!")
        print("   - 冻结后梯度被完全阻断（backward 直接报错）")
        print("   - 部分解冻后梯度只流向解冻参数")
        print("   - 模型可以安全用于下游任务（如 RL 策略梯度 / 对抗训练）")
    else:
        print("  ⚠ 部分测试未通过，请检查上述输出。")

    return all_passed


if __name__ == "__main__":
    main()
