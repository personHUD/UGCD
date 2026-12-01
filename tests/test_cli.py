import pytest

from meta7.cli import parse_args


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


def test_simple_etth1_invocation():
    args = parse_args(["--dataset", "etth1", "--preset", "etth1-simple", "--stage", "meta"])
    assert args.dataset == "etth1"
    assert args.preset == "etth1-simple"


def test_num_gen_multiplier_is_forwarded_to_formal_cli():
    args = parse_args([
        "--dataset", "etth2", "--models", "DLinear", "--stage", "meta",
        "--num-gen", "2",
    ])
    assert args.num_gen == 2.0


def test_inline_evaluation_can_be_disabled():
    args = parse_args([
        "--dataset", "etth2", "--models", "DLinear", "--stage", "meta",
        "--no-inline-evaluation",
    ])
    assert args.inline_evaluation is False


@pytest.mark.parametrize("model", ADDED_MODELS)
def test_added_model_is_accepted_by_cli(model):
    args = parse_args(["--dataset", "etth1", "--models", model, "--stage", "meta"])
    assert args.models == [model]
