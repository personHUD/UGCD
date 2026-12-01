# -*- coding: utf-8 -*-
"""
Downstream Model Evaluator
封装多个下游预测模型的训练与参数保存。

默认模型: MICN, RLinear, TimeXer

用法:
    # 1) 命令行
    python run_downstream_evaluator.py --dataset etth1 --gen_mode CTD_Mamba_Diff

    # 2) 作为模块调用
    from run_downstream_evaluator import DownstreamEvaluator
    ev = DownstreamEvaluator(
        dataset='etth1',
        gen_mode='CTD_Mamba_Diff',   # None 表示仅用真实数据
        models=['MICN', 'RLinear', 'TimeXer'],
        device='cuda:0',
        save_dir='./evaluator_models',
        seed=12,
    )
    results = ev.run()
"""

import os
import sys

file_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, file_dir)

import argparse
import configparser
import copy
import random
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ── TSlib 导入 ──────────────────────────────────────────────
from TSlib.lib.BasicTrainer_sw import Trainer
from TSlib.lib.dataloader import get_dataloader, get_dataloader_gen
from TSlib.lib.metrics import MAE_torch
from TSlib.others.attn_lstm import Attn_LSTM
from TSlib.others.mLSTM import mLSTM
from TSlib.exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from TSlib.exp.exp_imputation import Exp_Imputation
from TSlib.exp.exp_short_term_forecasting import Exp_Short_Term_Forecast
from TSlib.exp.exp_anomaly_detection import Exp_Anomaly_Detection
from TSlib.exp.exp_classification import Exp_Classification


def setup_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def masked_mae_loss(scaler, mask_value):
    def loss(preds, labels):
        if scaler:
            preds = scaler.inverse_transform(preds)
            labels = scaler.inverse_transform(labels)
        return MAE_torch(pred=preds, true=labels, mask_value=mask_value)
    return loss

# 通过 Exp 框架加载的模型
EXP_MODELS = {
    'TimesNet', 'Autoformer', 'Transformer', 'Nonstationary_Transformer', 'DLinear',
    'FEDformer', 'Informer', 'LightTS', 'Reformer', 'ETSformer', 'PatchTST', 'Pyraformer',
    'MICN', 'Crossformer', 'FiLM', 'SegRNN', 'NLinear', 'RLinear', 'TSMixer',
    'PatchMixer', 'TimeXer', 'iTransformer', 'TimeMixer',
}

# 独立实现的模型
STANDALONE_MODELS = {
    'lstm-att': Attn_LSTM,
    'LSTM': mLSTM,
}

# Exp 任务映射
TASK_MAP = {
    'long_term_forecast': Exp_Long_Term_Forecast,
    'short_term_forecast': Exp_Short_Term_Forecast,
    'imputation': Exp_Imputation,
    'anomaly_detection': Exp_Anomaly_Detection,
    'classification': Exp_Classification,
}

# 各数据集默认 feature_mode（当配置文件未指定时）
DEFAULT_FEATURE_MODE: Dict[str, str] = {
    'etth1': 'S',
    'etth2': 'S',
    'AirQuality(bj)': 'M',
    'AirQuality(Italian)': 'M',
    'FD001': 'MS',
}


class DownstreamEvaluator:
    """下游评估器

    固定起点：
    所有模型从统一的base checkpoint 开始训练（真实数据预训练的参数）

    保存路径：
      - base checkpoint:  {save_dir}/{dataset}/base/{model}.pth
      - gen_mode 模型:    {save_dir}/{dataset}/{gen_mode}/{model}.pth

    dataset : str
        数据集名称，如 'etth1', 'FD001' 等。
    gen_mode : str or None
        生成模型名称 ('CTD_Mamba_Diff', 'TimeGAN', 'TimeVAE', 'Diffusion-TS')；
        传 None 则仅使用真实数据训练（产出 base checkpoint）。
    models : list[str]
        下游模型列表，默认 ['MICN', 'RLinear', 'TimeXer']。
    device : str
        训练设备，默认 'cuda:0'。
    save_dir : str
        模型参数保存根目录。
    seed : int
        基础随机种子。
    """

    def __init__(
        self,
        dataset: str,
        gen_mode: Optional[str] = None,
        models: Optional[List[str]] = None,
        device: str = 'cuda:0',
        save_dir: str = './evaluator_models',
        seed: int = 12,
    ):
        self.dataset = dataset
        self.gen_mode = gen_mode 
        self.models = models or ['MICN', 'RLinear', 'TimeXer']
        self.device = device
        self.save_dir = save_dir
        self.seed = seed

        # 派生路径
        self.base_dir = os.path.join(save_dir, dataset, 'base')  # 真实数据起点

        # 结果记录
        self.results: List[dict] = []
        self.best_states: Dict[str, dict] = {}

    # 读取配置

    def _load_config(self, model_name: str) -> configparser.ConfigParser:
        config_path = os.path.join('configs', self.dataset, f'{model_name}.conf')
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"配置文件不存在: {config_path}")
        cfg = configparser.ConfigParser()
        cfg.read(config_path, encoding='utf-8')
        return cfg

    def _build_args(self, cfg: configparser.ConfigParser, model_name: str):
        parser = argparse.ArgumentParser(description='DownstreamEvaluator')
        # basic
        task_name = cfg.get('train', 'task_name', fallback='long_term_forecast')
        parser.add_argument('--task_name', type=str, default=task_name)
        parser.add_argument('--is_training', type=int, default=1)
        parser.add_argument('--model_id', type=str, default=f'{self.dataset}_{model_name}')
        parser.add_argument('--model', type=str, default=model_name)
        parser.add_argument('--dataset', type=str, default=self.dataset)
        parser.add_argument('--mode', type=str, default='Train')
        parser.add_argument('--optim', type=str, default=cfg.get('train', 'optim', fallback='adam'))
        parser.add_argument('--device', type=str, default=self.device)

        # data
        parser.add_argument('--val_ratio', type=float, default=cfg.getfloat('data', 'val_ratio', fallback=0.2))
        parser.add_argument('--test_ratio', type=float, default=cfg.getfloat('data', 'test_ratio', fallback=0.2))
        parser.add_argument('--normalizer', type=str, default=cfg.get('data', 'normalizer', fallback='max01'))
        parser.add_argument('--stamp', type=lambda x: x.lower() == 'true', default=cfg.get('data', 'stamp', fallback='False'))
        parser.add_argument('--freq', type=str, default=cfg.get('data', 'freq', fallback='h'))

        # model
        parser.add_argument('--top_k', type=int, default=cfg.getint('model', 'top_k', fallback=5))
        parser.add_argument('--num_kernels', type=int, default=cfg.getint('model', 'num_kernels', fallback=6))
        parser.add_argument('--dec_in', type=int, default=cfg.getint('model', 'dec_in', fallback=1))
        parser.add_argument('--enc_in', type=int, default=cfg.getint('model', 'enc_in', fallback=1))
        parser.add_argument('--c_out', type=int, default=cfg.getint('model', 'c_out', fallback=1))
        parser.add_argument('--d_model', type=int, default=cfg.getint('model', 'd_model', fallback=512))
        parser.add_argument('--n_heads', type=int, default=cfg.getint('model', 'n_heads', fallback=8))
        parser.add_argument('--d_ff', type=int, default=cfg.getint('model', 'd_ff', fallback=2048))
        parser.add_argument('--moving_avg', type=int, default=cfg.getint('model', 'moving_avg', fallback=25))
        parser.add_argument('--factor', type=int, default=cfg.getint('model', 'factor', fallback=3))
        parser.add_argument('--embed', type=str, default=cfg.get('model', 'embed', fallback='timeF'))
        parser.add_argument('--dropout', type=float, default=cfg.getfloat('model', 'dropout', fallback=0.1))
        parser.add_argument('--timeenc', type=int, default=cfg.getint('model', 'timeenc', fallback=1))
        parser.add_argument('--e_layers', type=int, default=cfg.getint('model', 'e_layers', fallback=2))
        parser.add_argument('--d_layers', type=int, default=cfg.getint('model', 'd_layers', fallback=1))
        parser.add_argument('--column_wise', type=lambda x: x.lower() == 'true',
                            default=cfg.get('model', 'column_wise', fallback='False'))
        parser.add_argument('--output_attention', action='store_true', default=False)
        parser.add_argument('--activation', type=str, default='gelu')
        parser.add_argument('--distil', action='store_false', default=True)

        # train
        parser.add_argument('--test_action', action='store_true', default=False)
        parser.add_argument('--loss_func', type=str, default=cfg.get('train', 'loss_func', fallback='mae'))
        parser.add_argument('--seed', type=int, default=cfg.getint('train', 'seed', fallback=self.seed))
        parser.add_argument('--batch_size', type=int, default=cfg.getint('train', 'batch_size', fallback=32))
        parser.add_argument('--epochs', type=int, default=cfg.getint('train', 'epochs', fallback=50))
        parser.add_argument('--lr_init', type=float, default=cfg.getfloat('train', 'lr_init', fallback=1e-4))
        parser.add_argument('--lr_decay', type=eval, default=cfg.get('train', 'lr_decay', fallback='False'))
        parser.add_argument('--lr_decay_rate', type=float, default=cfg.getfloat('train', 'lr_decay_rate', fallback=0.1))
        parser.add_argument('--lr_decay_step', type=str, default=cfg.get('train', 'lr_decay_step', fallback='5,20,40,70'))
        parser.add_argument('--early_stop', type=eval, default=cfg.get('train', 'early_stop', fallback='True'))
        parser.add_argument('--early_stop_patience', type=int,
                            default=cfg.getint('train', 'early_stop_patience', fallback=10))
        parser.add_argument('--grad_norm', type=eval, default=cfg.get('train', 'grad_norm', fallback='False'))
        parser.add_argument('--max_grad_norm', type=int, default=cfg.getint('train', 'max_grad_norm', fallback=5))
        parser.add_argument('--teacher_forcing', type=eval, default=cfg.get('train', 'teacher_forcing', fallback='False'))
        parser.add_argument('--tf_decay_steps', type=int, default=cfg.getint('train', 'tf_decay_steps', fallback=2000))
        parser.add_argument('--real_value', type=eval, default=cfg.get('train', 'real_value', fallback='False'))

        # test
        parser.add_argument('--mae_thresh', type=eval, default=cfg.get('test', 'mae_thresh', fallback='None'))
        parser.add_argument('--mape_thresh', type=float, default=cfg.getfloat('test', 'mape_thresh', fallback=0.0))

        # log
        parser.add_argument('--log_step', type=int, default=cfg.getint('log', 'log_step', fallback=5))

        # forecasting
        parser.add_argument('--seq_len', type=int, default=cfg.getint('data', 'seq_len', fallback=96))
        parser.add_argument('--pred_len', type=int, default=cfg.getint('data', 'pred_len', fallback=12))
        parser.add_argument('--label_len', type=int, default=cfg.getint('data', 'label_len', fallback=48))
        parser.add_argument('--horizon', type=int, default=cfg.getint('data', 'horizon', fallback=16))

        # ── GPU
        parser.add_argument('--use_gpu', type=bool, default=True)
        parser.add_argument('--gpu', type=int, default=0)
        parser.add_argument('--use_multi_gpu', action='store_true', default=False)
        parser.add_argument('--devices', type=str, default='0,1,2,3')

        args = parser.parse_args([])

        args.ktype = cfg.get('train', 'ktype', fallback='normal')
        args.noise_ratio = cfg.getfloat('train', 'noise_ratio', fallback=0)

        if args.device == 'cpu':
            args.use_gpu = False
        elif args.device.startswith('cuda'):
            if torch.cuda.is_available():
                gpu_id = int(args.device.split(':')[-1]) if ':' in args.device else 0
                torch.cuda.set_device(gpu_id)
                args.use_gpu = True
            else:
                args.device = 'cpu'
                args.use_gpu = False

        # ── log_dir ──
        current_time = datetime.now().strftime('%Y%m%d%H%M%S')
        args.log_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)),
                                    'evaluator_logs', self.dataset, model_name, current_time)

        return args

    def _detect_feature_mode(self, cfg: configparser.ConfigParser) -> str:
        feature = cfg.get('data', 'feature_mode', fallback=None)
        if feature is not None:
            return feature
        return DEFAULT_FEATURE_MODE.get(self.dataset, 'MS')

    def _base_path(self, model_name: str) -> str:
        return os.path.join(self.base_dir, f'{model_name}.pth')

    def _gen_save_dir(self, gen_mode: str) -> str:
        return os.path.join(self.save_dir, self.dataset, gen_mode)

    def _get_dataloaders(self, args, feature: str, gen_mode: Optional[str] = None):
        
        # 加载数据

        gm = gen_mode if gen_mode is not None else self.gen_mode
        if gm is None:
            print(f"[Data] 仅加载真实数据 (dataset={self.dataset})")
            return get_dataloader(args, feature=feature)
        else:
            print(f"[Data] 加载真实+生成数据 (gen_mode={gm})")
            return get_dataloader_gen(args, feature=feature, gen_mode=gm)

    def _build_model(self, args, model_name: str):
        if model_name in EXP_MODELS:
            task_name = args.task_name
            ExpClass = TASK_MAP.get(task_name, Exp_Long_Term_Forecast)
            exp = ExpClass(args)
            model = exp.model
        elif model_name in STANDALONE_MODELS:
            model = STANDALONE_MODELS[model_name](args)
        else:
            raise ValueError(f"不支持的模型: {model_name}。可选: {sorted(EXP_MODELS | set(STANDALONE_MODELS.keys()))}")
        return model


    def _ensure_base_checkpoint(self, model_name: str):
        """确保base checkpoint存在；若不存在则自动训练"""
        base_path = self._base_path(model_name)
        if os.path.exists(base_path):
            print(f"[Base] checkpoint 已存在: {base_path}")
            return

        print(f"\n[Base] checkpoint 缺失，自动训练（仅真实数据）: {model_name}")
        saved_gen_mode = self.gen_mode
        self.gen_mode = None
        try:
            best_state, _, _ = self._train_one_model(model_name, for_base=True)
            os.makedirs(self.base_dir, exist_ok=True)
            torch.save(best_state, base_path)
            print(f"[Base] 已保存: {base_path}")
        finally:
            self.gen_mode = saved_gen_mode

    # 单模型训练

    def _train_one_model(
        self, model_name: str, for_base: bool = False
    ) -> Tuple[dict, dict, pd.DataFrame]:
        gen_mode_label = 'base' if for_base else (self.gen_mode or 'real_only')
        print(f"\n{'='*60}")
        print(f"[Evaluator] 开始训练: dataset={self.dataset}, model={model_name}, mode={gen_mode_label}")
        print(f"{'='*60}")

        # 1. 读取配置
        cfg = self._load_config(model_name)

        # 2. 构建 args
        args = self._build_args(cfg, model_name)

        # 3. 特征
        feature = self._detect_feature_mode(cfg)
        # 如果配置文件未指定 feature_mode，根据 feature 重写 enc_in/dec_in/c_out
        if cfg.get('data', 'feature_mode', fallback=None) is None:
            if feature == 'S':
                args.enc_in = 1; args.dec_in = 1; args.c_out = 1
            elif feature == 'M':
                pass
            elif feature == 'MS':
                pass

        # 4. 加载数据
        data_gen_mode = None if for_base else self.gen_mode
        train_loader, val_loader, test_loader = self._get_dataloaders(args, feature, gen_mode=data_gen_mode)

        # 5. 构建模型
        setup_seed(args.seed)
        model = self._build_model(args, model_name)

        # 6. 参数初始化
        if for_base:
            # base 训练：从随机初始化开始
            if model_name != 'TimeMixer':
                for p in model.parameters():
                    if p.dim() > 1:
                        nn.init.kaiming_uniform_(p, mode='fan_in', nonlinearity='relu')
                    else:
                        nn.init.uniform_(p)
        else:
            # gen_mode 训练：加载 base checkpoint 作为统一起点
            base_path = self._base_path(model_name)
            if os.path.exists(base_path):
                print(f"[Init] 加载 base checkpoint 作为起点: {base_path}")
                model.load_state_dict(torch.load(base_path, map_location=args.device))
            else:
                print(f"[Init] WARNING: base checkpoint 不存在，回退到随机初始化")
                if model_name != 'TimeMixer':
                    for p in model.parameters():
                        if p.dim() > 1:
                            nn.init.kaiming_uniform_(p, mode='fan_in', nonlinearity='relu')
                        else:
                            nn.init.uniform_(p)

        # 7. 损失函数
        loss_func = args.loss_func
        if loss_func == 'mask_mae':
            loss = masked_mae_loss(None, mask_value=0.0)
        elif loss_func == 'mae':
            loss = torch.nn.L1Loss().to(args.device)
        elif loss_func == 'mse':
            loss = torch.nn.MSELoss().to(args.device)
        else:
            raise ValueError(f"不支持的 loss_func: {loss_func}")

        # 8. 优化器
        if args.optim == 'sgd':
            optimizer = torch.optim.SGD(model.parameters(), lr=args.lr_init)
        elif args.optim == 'adam':
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr_init, eps=1e-8,
                                         weight_decay=0, amsgrad=False)
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr_init)

        # 9. 学习率衰减
        lr_scheduler = None
        if args.lr_decay:
            print('Applying learning rate decay.')
            lr_decay_steps = [int(i) for i in args.lr_decay_step.split(',')]
            lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer, milestones=lr_decay_steps, gamma=args.lr_decay_rate)

        # 10. 训练
        trainer = Trainer(
            args.ktype, model, loss, optimizer,
            train_loader, val_loader, test_loader,
            None, args, lr_scheduler=lr_scheduler,
        )
        trainer.train()

        # 11. 提取 best_model
        best_state = copy.deepcopy(model.state_dict())

        # 12. 收集指标
        metrics = {
            'dataset': args.dataset,
            'model': model_name,
            'gen_mode': self.gen_mode or 'real_only',
            'best_val_loss': None,
        }
        if not trainer.results.empty:
            last_row = trainer.results.iloc[-1]
            metrics.update({
                'MAE': last_row.get('MAE', None),
                'RMSE': last_row.get('RMSE', None),
                'MAPE': last_row.get('MAPE', None),
                'epochs': last_row.get('steps', None),
            })

        print(f"[Evaluator] {model_name} 完成: MAE={metrics.get('MAE')}, RMSE={metrics.get('RMSE')}")

        results_df = trainer.results if hasattr(trainer, 'results') else pd.DataFrame()

        del model, trainer, optimizer
        torch.cuda.empty_cache()

        return best_state, metrics, results_df


    def _save_model(self, model_name: str, state_dict: dict, for_base: bool = False):
        """保存模型
        - for_base=True  → {save_dir}/{dataset}/base/{model}.pth
        - for_base=False → {save_dir}/{dataset}/{gen_mode}/{model}.pth
        """
        if for_base:
            out_dir = self.base_dir
            filename = f'{model_name}.pth'
        else:
            gen_mode = self.gen_mode or 'real_only'
            out_dir = self._gen_save_dir(gen_mode)
            filename = f'{model_name}.pth'

        os.makedirs(out_dir, exist_ok=True)
        save_path = os.path.join(out_dir, filename)
        torch.save(state_dict, save_path)
        print(f"[Save] {model_name} → {save_path}")

    # 主训练

    def run(self) -> pd.DataFrame:
        """
        串行训练：
          1. 若 gen_mode 非 None → 确保每个模型的 base checkpoint 存在
          2. 依次训练每个模型（从 base checkpoint 出发）
          3. 保存到对应 gen_mode 子目录
        """
        print(f"\n{'#'*60}")
        print(f"# DownstreamEvaluator: dataset={self.dataset}, gen_mode={self.gen_mode or 'real_only'}")
        print(f"# Models: {self.models}")
        print(f"# Save dir: {self.save_dir}")
        print(f"{'#'*60}")

        if self.gen_mode is not None:
            print("\n[Step 0] 检查 base checkpoint（真实数据预训练参数）...")
            for model_name in self.models:
                self._ensure_base_checkpoint(model_name)

        all_metrics = []
        for model_name in self.models:
            for_base = (self.gen_mode is None)
            best_state, metrics, _ = self._train_one_model(model_name, for_base=for_base)
            self.best_states[model_name] = best_state
            self._save_model(model_name, best_state, for_base=for_base)
            all_metrics.append(metrics)
            self.results.append(metrics)

        # 汇总
        summary_df = pd.DataFrame(all_metrics)
        tag = self.gen_mode if self.gen_mode else 'base'
        summary_dir = self.base_dir if self.gen_mode is None else self._gen_save_dir(self.gen_mode)
        summary_path = os.path.join(summary_dir, f'eval_summary_{tag}.csv')
        os.makedirs(os.path.dirname(summary_path), exist_ok=True)
        summary_df.to_csv(summary_path, index=False)
        print(f"\n[Summary] 结果汇总已保存至 {summary_path}")
        print(summary_df.to_string(index=False))
        print("\n本轮[Evaluator]训练完成。")

        return summary_df




if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Downstream Model Evaluator')
    parser.add_argument('--dataset', type=str, default='etth1', help='数据集名称')
    parser.add_argument('--gen_mode', type=str, default=None,
                        help='生成模型 (CTD_Mamba_Diff, TimeGAN, TimeVAE, Diffusion-TS)，不传则仅用真实数据')
    parser.add_argument('--models', type=str, nargs='+', default=['MICN', 'RLinear', 'TimeXer'],
                        help='下游模型列表')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--save_dir', type=str, default='./evaluator_models')
    parser.add_argument('--seed', type=int, default=12)
    args_cli = parser.parse_args()

    evaluator = DownstreamEvaluator(
        dataset=args_cli.dataset,
        gen_mode=args_cli.gen_mode,
        models=args_cli.models,
        device=args_cli.device,
        save_dir=args_cli.save_dir,
        seed=args_cli.seed,
    )
    evaluator.run()
