# -*- coding: utf-8 -*-
"""诊断：跑 3 个 epoch，计时并开启 faulthandler，观察是否静默退出。"""
import os, sys, time, faulthandler, signal
faulthandler.enable()

_RUN_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_DIR = os.path.dirname(os.path.dirname(_RUN_DIR))
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)
if _RUN_DIR not in sys.path:
    sys.path.insert(0, _RUN_DIR)

os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
import numpy as np
import random
from lib.config_loader import ConfigLoader
from lib.condition import build_conditions
from TSlib.lib.dataloader import real_data_loading, full_real_data_loading
from modules.model import CTD_Mamba_Diff

random.seed(3407); np.random.seed(3407); torch.manual_seed(3407)

data_name = "AirQuality(bj)"
opt = ConfigLoader(os.path.join(_RUN_DIR, 'config', 'AirQuality(bj).conf'))
train_data, val_data, test_data, train_data_g = real_data_loading(data_name, opt.feature_mode)
_, _, _, train_data_g_full, _, _ = full_real_data_loading(data_name)
conditions = build_conditions(data_name, ori_data=train_data_g_full)
condition_tensor = torch.tensor(conditions, dtype=torch.float32)
if condition_tensor.shape[0] != train_data_g.shape[0]:
    idx = np.random.choice(condition_tensor.shape[0], train_data_g.shape[0], replace=False)
    condition_tensor = condition_tensor[idx]

print("GPU memory before model:", torch.cuda.memory_allocated()/1e6, "MB", flush=True)
model = CTD_Mamba_Diff(opt, train_data_g)
print("GPU memory after model:", torch.cuda.memory_allocated()/1e6, "MB", flush=True)

# 手动跑少量 epoch（复制 train_diff 逻辑，加入计时和 try/except）
from torch import optim
from torch.optim.lr_scheduler import CosineAnnealingLR
model.train()
optimizer = optim.AdamW(model.parameters(), lr=float(opt.lr), weight_decay=float(opt.weight_decay))
scheduler = CosineAnnealingLR(optimizer, **opt.lr_scheduler_params)
train_tensor = model.train_tensor_std.to(model.device)
conds = condition_tensor.to(model.device)
dataset = torch.utils.data.TensorDataset(train_tensor, conds)
dataloader = torch.utils.data.DataLoader(dataset, batch_size=opt.batch_size, shuffle=True, drop_last=True)

accum_steps = opt.grad_accumulation_steps
for epoch in range(3):
    t0 = time.time()
    total_loss = 0.0
    optimizer.zero_grad()
    try:
        for step, batch in enumerate(dataloader):
            x0, cond = batch[0].to(model.device), batch[1].to(model.device)
            t = torch.randint(1, model.T + 1, (x0.shape[0],), device=model.device)
            xt, target = model.diffusion_forward(x0, t)
            pred = model(xt, cond, t, use_condition=True)
            loss = torch.nn.functional.mse_loss(pred, target).mean()
            loss.backward()
            total_loss += loss.item() * accum_steps
            if (step + 1) % accum_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(opt.grad_clip))
                optimizer.step()
                optimizer.zero_grad()
        avg = total_loss / len(dataloader)
        print(f"[DIAG epoch {epoch+1}] loss={avg:.6f} time={time.time()-t0:.1f}s gpu_mem={torch.cuda.memory_allocated()/1e6:.0f}MB", flush=True)
        scheduler.step()
    except BaseException as e:
        print("!! EXCEPTION INSIDE EPOCH:", type(e).__name__, e, flush=True)
        raise
print("DIAG done, exit normally", flush=True)
