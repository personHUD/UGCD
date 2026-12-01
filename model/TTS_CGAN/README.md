# TTS-CGAN in GenDataCode

This integration adapts the upstream Transformer conditional GAN to the
variable sequence lengths and feature counts used by GenDataCode. It writes
the same file consumed by every other generator:

```text
model/TTS_CGAN/output/<dataset>/tts_cgan_downstream.npy   # [N, seq_len, features]
```

Run from the `GenDataCode` directory:

```powershell
python model/TTS_CGAN/run_tts_cgan.py etth1 --epochs 200 --protocol downstream
python model/TTS_CGAN/run_tts_cgan.py FD001 --feature MS --epochs 300 --protocol downstream
# 质量表协议
python model/TTS_CGAN/run_tts_cgan.py etth2 --protocol quality
```

Run the common downstream comparison with
`--variants TTS-CGAN`. It uses the same DLinear/MICN/PatchMixer TSTR pipeline
as TimeGAN, TimeVAE, MTS-CGAN and WaveSwitch. Existing `<dataset>.npy` files
remain readable for backward compatibility.
