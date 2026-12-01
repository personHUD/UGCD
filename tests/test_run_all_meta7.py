from pathlib import Path

from scripts import run_all_meta7


def test_formal_sweep_parameters_and_scope():
    assert len(run_all_meta7.DATASETS) == 5
    assert len(run_all_meta7.MODELS) == 8
    assert run_all_meta7.INNER_DIFF_STEPS == 10
    assert run_all_meta7.NUM_GEN == 1.0
    assert run_all_meta7.OUTER_EARLY_STOP is True


def test_command_uses_meta_only_and_forwards_formal_parameters(tmp_path: Path):
    command = run_all_meta7.build_command("etth1", "DLinear", tmp_path)
    assert command[command.index("--stage") + 1] == "meta"
    assert command[command.index("--inner-diff-steps") + 1] == "10"
    assert command[command.index("--num-gen") + 1] == "1.0"
    assert "--outer-early-stop" in command


def test_resume_policy_skips_success_and_retries_failure(monkeypatch):
    monkeypatch.setattr(run_all_meta7, "SKIP_SUCCESSFUL", True)
    monkeypatch.setattr(run_all_meta7, "RETRY_FAILED", True)
    assert run_all_meta7.should_run({"state": "completed"})[0] is False
    assert run_all_meta7.should_run({"state": "failed"})[0] is True
    assert run_all_meta7.should_run({"state": "running"})[0] is True
