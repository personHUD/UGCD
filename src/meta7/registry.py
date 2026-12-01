DATASETS = ("etth1", "etth2", "AirQuality(bj)", "AirQuality(Italian)", "FD001")
MODELS = (
    "Informer",
    "TimesNet",
    "RLinear",
    "TSMixer",
    "LSTM",
    "PatchTST",
    "Autoformer",
    "DLinear",
    "FEDformer",
    "iTransformer",
    "NLinear",
    "PatchMixer",
    "SegRNN",
    "TimeMixer",
    "TimeXer",
    "MICN",
)

PRESETS = {
    "all": MODELS,
    "etth1-simple": ("RLinear", "LSTM"),
    "etth2-pair": ("Informer", "PatchTST"),
    "fd001-fixed": ("Informer", "TimesNet"),
}
