# CTS baseline

`run_cts.py` implements the CTS pipeline from `CTS.pdf` for the four
GenDataCode datasets:

1. fit a window VAE and cache `mu`/`logvar`;
2. cluster the numeric condition representation;
3. use DCS (near and far condition clusters) and NNS (nearest latent samples);
4. fit a decision-tree mapping from selected conditions to VAE means;
5. sample around the mapped mean and decode with the VAE.

The output uses the same protocol multipliers as the comparison table and is
written to `model/CTS/output/<dataset>/cts_downstream.npy`. The companion
`.pt` file stores the VAE and latent cache for reproducibility.

Example (run from `GenDataCode`):

```powershell
python model\CTS\run_cts.py etth1 --protocol downstream
python model\CTS\run_cts.py etth2 --protocol downstream
python model\CTS\run_cts.py "AirQuality(Italian)" --protocol downstream
python model\CTS\run_cts.py FD001 --protocol downstream
```

The downstream runner automatically applies the validated common settings:
DLinear/MICN use `lr_multiplier=0.5`, and PatchMixer uses
`lr_multiplier=2.0`. CTS is then selected with `--variants CTS` or included
in the default set together with MTS-CGAN, TTS-CGAN, and CTD.
