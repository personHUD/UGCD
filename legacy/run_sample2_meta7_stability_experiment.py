"""Isolated Meta7 stability experiment.

This file intentionally leaves the production Meta7 and model sources untouched.
Experiment A detaches PatchTST's per-sample standard deviation.
Experiment B clips LSTM outer meta-gradients to a global norm of 1.0.
"""

from run_sample2_meta7 import *  # noqa: F401,F403
import run_sample2_meta7 as _base
from TSlib.models import PatchTST as _patchtst_module

if os.environ.get('META7_SKIP_PLOTS') == '1':
    plt.savefig = lambda *args, **kwargs: None
    print('[EXPERIMENT] matplotlib savefig disabled to avoid host plotting stall')

if os.environ.get('META7_SKIP_BUILTIN_EVAL') == '1':
    def _skip_builtin_eval(*args, **kwargs):
        print('[EXPERIMENT] built-in A/B evaluation skipped; comparison stage will run separately')
        return {}
    _base._evaluate_downstream_benefit = _skip_builtin_eval


_ctd_override = os.environ.get('META7_CTD_CKPT_OVERRIDE')
_vae_override = os.environ.get('META7_VAE_CKPT_OVERRIDE')
if _ctd_override or _vae_override:
    _original_torch_load = torch.load

    def _load_with_experimental_ctd(path, *args, **kwargs):
        normalized = str(path).replace('\\', '/').lower()
        if (_ctd_override and
                normalized.endswith('/checkpoint/ctd_mamba_best.pth')):
            print(f'[EXPERIMENT] CTD checkpoint override: {_ctd_override}')
            path = _ctd_override
        elif (_vae_override and
              normalized.endswith('_seq_condition_vae.pth')):
            print(f'[EXPERIMENT] VAE checkpoint override: {_vae_override}')
            path = _vae_override
        return _original_torch_load(path, *args, **kwargs)

    torch.load = _load_with_experimental_ctd


def _forecast_with_detached_stdev(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
    means = x_enc.mean(1, keepdim=True).detach()
    x_enc = x_enc - means
    stdev = torch.sqrt(
        torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5
    ).detach()
    x_enc = x_enc / stdev

    x_enc = x_enc.permute(0, 2, 1)
    enc_out, n_vars = self.patch_embedding(x_enc)
    enc_out, attns = self.encoder(enc_out)
    enc_out = torch.reshape(
        enc_out, (-1, n_vars, enc_out.shape[-2], enc_out.shape[-1]))
    enc_out = enc_out.permute(0, 1, 3, 2)
    dec_out = self.head(enc_out).permute(0, 2, 1)
    dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(
        1, self.pred_len, 1)
    dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(
        1, self.pred_len, 1)
    return self.out_proj(dec_out)


# Process-local monkey patch: no production source file is changed.
_patchtst_module.Model.forecast = _forecast_with_detached_stdev


class StabilityExperimentSampler(_base.MetaCondOptSampler):
    """Meta7 sampler with LSTM-only outer gradient clipping."""

    def _build_meta_model(self):
        super()._build_meta_model()
        if self.model_names == ['LSTM']:
            optimizer = self.optimizer_cond
            original_step = optimizer.step

            def clipped_step(*step_args, **step_kwargs):
                params = [
                    p for group in optimizer.param_groups
                    for p in group['params'] if p.grad is not None
                ]
                norm = torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
                print(f'[OuterClip] pre_clip_norm={float(norm):.8e} max_norm=1.0')
                return original_step(*step_args, **step_kwargs)

            optimizer.step = clipped_step
            print('[EXPERIMENT] LSTM outer gradient clipping enabled: max_norm=1.0')


_base.MetaCondOptSampler = StabilityExperimentSampler


if __name__ == '__main__':
    print('[EXPERIMENT] PatchTST stdev detach enabled process-locally')
    _base.main()
