$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot | Split-Path -Parent
$python = 'D:\Anaconda\envs\GenDataCode\python.exe'
$jobs = @(
  @{ Dataset='etth1'; Feature='S' },
  @{ Dataset='etth2'; Feature='S' },
  @{ Dataset='AirQuality(Italian)'; Feature='M' },
  @{ Dataset='FD001'; Feature='MS' }
)
foreach ($j in $jobs) {
  $out = Join-Path $PSScriptRoot ("output\{0}\tts_cgan_downstream_new.npy" -f $j.Dataset)
  & $python (Join-Path $PSScriptRoot 'run_tts_cgan.py') $j.Dataset `
    --feature $j.Feature --protocol downstream --epochs 200 `
    --out $out
  if ($LASTEXITCODE -ne 0) { throw "TTS-CGAN failed: $($j.Dataset)" }
}
