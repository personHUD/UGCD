import torch
import pytest

from meta7.engine import (
    MetaCondOptSampler,
    _load_inner_initial_state_for_downstream,
    functional_model_predict,
    model_predict,
)


ADDED_MODELS = (
    "Autoformer",
    "DLinear",
    "FEDformer",
    "iTransformer",
    "NLinear",
    "PatchMixer",
    "SegRNN",
    "TimeMixer",
    "TimeXer",
)


@pytest.mark.parametrize("model_name", ADDED_MODELS)
def test_added_model_supports_meta7_prediction_paths(model_name):
    sampler = MetaCondOptSampler.__new__(MetaCondOptSampler)
    sampler.dataset_name = "etth1"
    sampler.device = torch.device("cpu")
    sampler._X_original_np = None

    config = sampler._load_config(model_name)
    args = sampler._build_args(config, model_name)
    args.use_gpu = False
    model = sampler._build_model(args, model_name, quiet=True)

    x_past = torch.randn(2, args.seq_len, args.enc_in)
    x_future = torch.randn(2, args.pred_len, args.c_out)
    expected_shape = (2, args.pred_len, args.c_out)

    prediction = model_predict(model, x_past, x_future, sampler.device)
    functional_prediction = functional_model_predict(
        model,
        dict(model.named_parameters()),
        x_past,
        x_future,
        sampler.device,
    )

    assert prediction.shape == expected_shape
    assert functional_prediction.shape == expected_shape
    assert functional_prediction.requires_grad


def test_only_micn_reuses_inner_initial_state_for_downstream():
    inner_model = torch.nn.Linear(3, 2)
    with torch.no_grad():
        inner_model.weight.fill_(0.25)
        inner_model.bias.fill_(-0.5)
    inner_state = {
        name: value.detach().cpu().clone()
        for name, value in inner_model.state_dict().items()
    }

    micn_a = torch.nn.Linear(3, 2)
    micn_b = torch.nn.Linear(3, 2)
    assert _load_inner_initial_state_for_downstream(micn_a, 'MICN', inner_state)
    assert _load_inner_initial_state_for_downstream(micn_b, 'MICN', inner_state)
    for name, expected in inner_state.items():
        assert torch.equal(micn_a.state_dict()[name], expected)
        assert torch.equal(micn_b.state_dict()[name], expected)

    other_model = torch.nn.Linear(3, 2)
    before = {name: value.clone() for name, value in other_model.state_dict().items()}
    assert not _load_inner_initial_state_for_downstream(
        other_model, 'Informer', inner_state)
    for name, expected in before.items():
        assert torch.equal(other_model.state_dict()[name], expected)
