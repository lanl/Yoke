"""Tests for yoke.harnesses.base.HarnessStudy."""

import argparse
from pathlib import Path

import pytest

from yoke.harnesses.base import HarnessStudy
from yoke.helpers import cli


def test_slurm_continuation_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """continuation_setup writes restart input/slurm files for SLURM."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "training_input.tmpl").write_text("load <CHECKPOINT>")
    (tmp_path / "training_slurm.tmpl").write_text(
        "execute <INPUTFILE> at epoch <epochIDX>"
    )

    checkpoint = "path/to/check"
    study_idx = 2
    last_epoch = 5
    out_file = HarnessStudy.continuation_setup(
        checkpoint, study_idx, last_epoch, "slurm"
    )

    expected_input = "study002_restart_training_epoch0006.input"
    expected_slurm = "study002_restart_training_epoch0006.slurm"
    assert out_file == expected_slurm

    inp = tmp_path / expected_input
    slurm = tmp_path / expected_slurm
    assert inp.exists() and slurm.exists()

    inp_text = inp.read_text()
    slurm_text = slurm.read_text()
    assert "<CHECKPOINT>" not in inp_text and checkpoint in inp_text
    assert "<INPUTFILE>" not in slurm_text and expected_input in slurm_text
    assert "<epochIDX>" not in slurm_text and f"{last_epoch + 1:04d}" in slurm_text


def test_shell_continuation_setup_case_insensitive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """continuation_setup writes restart input/shell files, case-insensitive."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "training_input.tmpl").write_text("run <CHECKPOINT>")
    (tmp_path / "training_shell.tmpl").write_text("bash <INPUTFILE> resume <epochIDX>")

    checkpoint = "resume.ckpt"
    study_idx = 3
    last_epoch = 7
    out_file = HarnessStudy.continuation_setup(
        checkpoint, study_idx, last_epoch, "ShElL"
    )

    expected_input = "study003_restart_training_epoch0008.input"
    expected_shell = "study003_restart_training_epoch0008.sh"
    assert out_file == expected_shell

    inp = tmp_path / expected_input
    shell = tmp_path / expected_shell
    assert inp.exists() and shell.exists()
    assert checkpoint in inp.read_text()

    shell_text = shell.read_text()
    assert expected_input in shell_text
    assert f"{last_epoch + 1:04d}" in shell_text


def test_default_submission_type(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """continuation_setup defaults to SLURM when no type is specified."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "training_input.tmpl").write_text("dflt <CHECKPOINT>")
    (tmp_path / "training_slurm.tmpl").write_text("job <INPUTFILE> <epochIDX>")

    checkpoint = "default.ckpt"
    study_idx = 4
    last_epoch = 1
    out_file = HarnessStudy.continuation_setup(checkpoint, study_idx, last_epoch)

    expected_slurm = "study004_restart_training_epoch0002.slurm"
    assert out_file == expected_slurm
    assert (tmp_path / expected_slurm).exists()


def test_invalid_submission_type_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """continuation_setup rejects unsupported submission systems."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "training_input.tmpl").write_text("fail <CHECKPOINT>")

    with pytest.raises(ValueError):
        HarnessStudy.continuation_setup("x", 0, 0, "batch")


def test_constructor_rejects_invalid_submission_type(tmp_path: Path) -> None:
    """The HarnessStudy constructor rejects unsupported submission systems."""
    with pytest.raises(ValueError):
        HarnessStudy(
            rundir=str(tmp_path / "runs"),
            template_dir=str(tmp_path),
            cp_file=str(tmp_path / "cp.txt"),
            submission_type="flux",
        )


def test_submit_job_executes_when_not_dryrun(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """submit_job invokes os.system with the configured submit command."""
    (tmp_path / "training_input.tmpl").write_text("x\n")
    (tmp_path / "training_slurm.tmpl").write_text("y\n")
    harness = HarnessStudy(
        rundir=str(tmp_path / "runs"),
        template_dir=str(tmp_path),
        cp_file=str(tmp_path / "cp.txt"),
        submission_type="slurm",
        dryrun=False,
    )

    calls: list[str] = []
    monkeypatch.setattr("os.system", lambda cmd: calls.append(cmd) or 0)

    study_dir = tmp_path / "runs" / "study_001"
    study_dir.mkdir(parents=True)
    harness.submit_job(study_dir, study_dir / "study001_START.slurm")

    assert len(calls) == 1
    assert "sbatch study001_START.slurm" in calls[0]


def test_render_template_includes_optional_block_when_key_present(
    tmp_path: Path,
) -> None:
    """render_template keeps an optional block when its key is in the subs."""
    tmpl = tmp_path / "training_input.tmpl"
    tmpl.write_text(
        "--studyIDX=<studyIDX>\n"
        "# <<optional:CONTINUATION>>\n"
        "--continuation\n"
        "--checkpoint=<CHECKPOINT>\n"
        "# <<end>>\n"
        "--done\n"
    )
    harness = HarnessStudy(
        rundir=str(tmp_path / "runs"),
        template_dir=str(tmp_path),
        cp_file=str(tmp_path / "cp.txt"),
        submission_type="slurm",
    )

    rendered = harness.render_template(
        tmpl, {"studyIDX": 3, "CONTINUATION": True, "CHECKPOINT": "ckpt.pt"}
    )

    assert "--studyIDX=003" in rendered
    assert "--continuation" in rendered
    assert "--checkpoint=ckpt.pt" in rendered
    assert "--done" in rendered
    # Marker lines are stripped from output.
    assert "<<optional:" not in rendered
    assert "<<end>>" not in rendered


def test_render_template_omits_optional_block_when_key_absent(
    tmp_path: Path,
) -> None:
    """render_template drops an optional block when its key is missing."""
    tmpl = tmp_path / "training_input.tmpl"
    tmpl.write_text(
        "--studyIDX=<studyIDX>\n"
        "# <<optional:CONTINUATION>>\n"
        "--continuation\n"
        "--checkpoint=<CHECKPOINT>\n"
        "# <<end>>\n"
        "--done\n"
    )
    harness = HarnessStudy(
        rundir=str(tmp_path / "runs"),
        template_dir=str(tmp_path),
        cp_file=str(tmp_path / "cp.txt"),
        submission_type="slurm",
    )

    rendered = harness.render_template(tmpl, {"studyIDX": 3})

    assert "--studyIDX=003" in rendered
    assert "--continuation" not in rendered
    # The <CHECKPOINT> token never appears because the whole block is skipped.
    assert "<CHECKPOINT>" not in rendered
    assert "--checkpoint" not in rendered
    assert "--done" in rendered


def test_load_hyperparameters_parses_rows_index_and_comments(
    tmp_path: Path,
) -> None:
    """load_hyperparameters returns one dict per row, keyed by studyIDX."""
    csv = tmp_path / "hyperparameters.csv"
    csv.write_text(
        "# a comment line describing the study\n"
        "studyIDX,init_learnrate,batch_size\n"
        "1,0.001,8\n"
        "# inline comment / ignored row description\n"
        "2,0.002,16\n"
    )
    harness = HarnessStudy(
        rundir=str(tmp_path / "runs"),
        template_dir=str(tmp_path),
        cp_file=str(tmp_path / "cp.txt"),
        submission_type="slurm",
    )

    studies = harness.load_hyperparameters(str(csv))

    assert len(studies) == 2
    assert studies[0]["studyIDX"] == 1
    assert isinstance(studies[0]["studyIDX"], int)
    assert studies[0]["init_learnrate"] == pytest.approx(0.001)
    assert studies[0]["batch_size"] == 8
    assert isinstance(studies[0]["batch_size"], int)
    assert studies[1]["studyIDX"] == 2
    assert studies[1]["init_learnrate"] == pytest.approx(0.002)
    assert studies[1]["batch_size"] == 16


def _write_single_template_harness(harness_dir: Path, submission_type: str) -> None:
    """Write a minimal single-template harness for round-trip testing.

    Args:
        harness_dir (Path): Directory to populate with harness config files.
        submission_type (str): Submission system to build templates for.
    """
    config = HarnessStudy.SUBMISSION_SYSTEMS[submission_type]

    (harness_dir / "hyperparameters.csv").write_text(
        "studyIDX,init_learnrate\n1,0.001\n"
    )
    (harness_dir / "cp_files.txt").write_text("train.py\n")
    (harness_dir / "train.py").write_text("print('train')\n")

    # Single input template with an optional continuation block.
    (harness_dir / "training_input.tmpl").write_text(
        "--init_learnrate=<init_learnrate>\n"
        "--studyIDX=<studyIDX>\n"
        "# <<optional:CONTINUATION>>\n"
        "--continuation\n"
        "--checkpoint=<CHECKPOINT>\n"
        "# <<end>>\n"
    )
    # Single submission template referencing INPUTFILE and epochIDX.
    (harness_dir / config["template"]).write_text(
        "#!/bin/bash\n"
        "#JOB study<studyIDX> epoch <epochIDX>\n"
        "python train.py @<INPUTFILE>\n"
    )


def _write_evaluation_templates(harness_dir: Path, submission_type: str) -> None:
    """Add minimal evaluation templates to a test harness."""
    config = HarnessStudy.EVALUATION_SYSTEMS[submission_type]
    (harness_dir / "evaluation_input.tmpl").write_text(
        "--checkpoint=<CHECKPOINT>\n"
        "--output=testing_<studyIDX>_<STEM>_<init_learnrate>.csv\n"
    )
    (harness_dir / config["template"]).write_text(
        "python eval.py @<INPUTFILE> stem=<STEM>\n"
    )


@pytest.mark.parametrize("submission_type", ["slurm", "shell"])
def test_generate_then_continuation_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    submission_type: str,
) -> None:
    """generate_tmpl_inputs then continuation_setup produce valid restart files.

    Renders a study's continuation templates via ``run_study`` (dryrun), then
    runs the compute-node ``continuation_setup`` from the study directory and
    asserts the restart input/submission files are well-formed.
    """
    config = HarnessStudy.SUBMISSION_SYSTEMS[submission_type]

    harness_dir = tmp_path / "harness"
    harness_dir.mkdir()
    _write_single_template_harness(harness_dir, submission_type)

    monkeypatch.chdir(harness_dir)

    harness = HarnessStudy(
        rundir="./runs",
        template_dir=".",
        cp_file="cp_files.txt",
        submission_type=submission_type,
        dryrun=True,
    )
    studies = harness.load_hyperparameters("hyperparameters.csv")
    for study in studies:
        harness.run_study(study)

    study_dir = harness_dir / "runs" / "study_001"

    # The continuation templates should be written and carry placeholders.
    cont_input_tmpl = (study_dir / "training_input.tmpl").read_text()
    assert "--continuation" in cont_input_tmpl
    assert "<CHECKPOINT>" in cont_input_tmpl

    cont_submit_tmpl = (study_dir / config["template"]).read_text()
    assert "<INPUTFILE>" in cont_submit_tmpl
    assert "<epochIDX>" in cont_submit_tmpl

    # Now emulate the compute-node continuation from within the study dir.
    monkeypatch.chdir(study_dir)
    checkpoint = "checkpoints/model_epoch0003.pt"
    study_idx = 1
    last_epoch = 3
    out_file = HarnessStudy.continuation_setup(
        checkpoint, study_idx, last_epoch, submission_type
    )

    ext = config["ext"]
    expected_input = "study001_restart_training_epoch0004.input"
    expected_submit = f"study001_restart_training_epoch0004.{ext}"
    assert out_file == expected_submit

    restart_input = (study_dir / expected_input).read_text()
    assert checkpoint in restart_input
    assert "<CHECKPOINT>" not in restart_input

    restart_submit = (study_dir / expected_submit).read_text()
    assert expected_input in restart_submit
    assert "0004" in restart_submit
    assert "<INPUTFILE>" not in restart_submit
    assert "<epochIDX>" not in restart_submit


def _run_dryrun_study(harness_dir: Path, submission_type: str) -> Path:
    """Render study 1 of a test harness with ``--dryrun`` and return its dir.

    Args:
        harness_dir (Path): Harness directory; must be the working directory.
        submission_type (str): Submission system to render for.

    Returns:
        Path: The rendered ``runs/study_001`` directory.
    """
    harness = HarnessStudy(
        rundir="./runs",
        template_dir=".",
        cp_file="cp_files.txt",
        submission_type=submission_type,
        dryrun=True,
    )
    for study in harness.load_hyperparameters("hyperparameters.csv"):
        harness.run_study(study)
    return harness_dir / "runs" / "study_001"


def _parsed_submission_type(input_path: Path) -> str:
    """Parse ``input_path`` as a train script would and return its submission type.

    Args:
        input_path (Path): Rendered ``@``-file to parse.

    Returns:
        str: The parsed ``--submissionType`` value.
    """
    parser = argparse.ArgumentParser(fromfile_prefix_chars="@")
    parser = cli.add_default_args(parser=parser)
    # The test template's other arguments belong to the train script.
    args, _ = parser.parse_known_args([f"@{input_path}"])
    return args.submissionType


@pytest.mark.parametrize("submission_type", ["slurm", "shell"])
def test_submission_type_carried_into_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    submission_type: str,
) -> None:
    """The study's submission type reaches the first and the restart inputs.

    Without it, the train script falls back to ``slurm`` on continuation and a
    shell study would resubmit itself with ``sbatch``.
    """
    harness_dir = tmp_path / "harness"
    harness_dir.mkdir()
    _write_single_template_harness(harness_dir, submission_type)
    monkeypatch.chdir(harness_dir)

    study_dir = _run_dryrun_study(harness_dir, submission_type)
    start_input = study_dir / "study001_START.input"
    assert _parsed_submission_type(start_input) == submission_type

    # continuation_setup copies the study template into each restart input.
    monkeypatch.chdir(study_dir)
    HarnessStudy.continuation_setup("model.pth", 1, 3, submission_type)
    restart_input = study_dir / "study001_restart_training_epoch0004.input"
    assert _parsed_submission_type(restart_input) == submission_type
    assert restart_input.read_text().count("--submissionType") == 1


def test_submission_type_not_duplicated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A template that already sets ``--submissionType`` is left unchanged."""
    harness_dir = tmp_path / "harness"
    harness_dir.mkdir()
    _write_single_template_harness(harness_dir, "shell")
    tmpl = harness_dir / "training_input.tmpl"
    tmpl.write_text(tmpl.read_text() + "--submissionType\nshell\n")
    monkeypatch.chdir(harness_dir)

    study_dir = _run_dryrun_study(harness_dir, "shell")

    for name in ("study001_START.input", "training_input.tmpl"):
        assert (study_dir / name).read_text().count("--submissionType") == 1


@pytest.mark.parametrize("submission_type", ["slurm", "shell"])
def test_evaluation_templates_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    submission_type: str,
) -> None:
    """Evaluation templates retain late-bound values then render per checkpoint."""
    harness_dir = tmp_path / "harness"
    harness_dir.mkdir()
    _write_single_template_harness(harness_dir, submission_type)
    _write_evaluation_templates(harness_dir, submission_type)
    monkeypatch.chdir(harness_dir)
    harness = HarnessStudy(
        rundir="./runs",
        template_dir=".",
        cp_file="cp_files.txt",
        submission_type=submission_type,
        dryrun=True,
    )
    harness.run_study(harness.load_hyperparameters("hyperparameters.csv")[0])
    study_dir = harness_dir / "runs" / "study_001"
    assert "<CHECKPOINT>" in (study_dir / "evaluation_input.tmpl").read_text()
    assert "<STEM>" in (study_dir / "evaluation_input.tmpl").read_text()
    monkeypatch.chdir(study_dir)
    checkpoint = "study001_modelState_epoch0012.pth"
    submission = HarnessStudy.evaluation_setup(checkpoint, 1, submission_type)
    config = HarnessStudy.EVALUATION_SYSTEMS[submission_type]
    stem = "study001_modelState_epoch0012"
    assert submission == f"study001_evaluation_{stem}.{config['ext']}"
    input_data = (study_dir / f"study001_evaluation_{stem}.input").read_text()
    assert checkpoint in input_data
    assert f"testing_001_{stem}_0.001.csv" in input_data
    assert f"study001_evaluation_{stem}.input" in (study_dir / submission).read_text()


def test_incomplete_evaluation_templates_raise(tmp_path: Path) -> None:
    """An enabled but incomplete evaluation configuration fails during setup."""
    (tmp_path / "evaluation_input.tmpl").write_text("--checkpoint=<CHECKPOINT>\n")
    with pytest.raises(ValueError, match="Evaluation requires both"):
        HarnessStudy(template_dir=str(tmp_path), rundir=str(tmp_path / "runs"))


@pytest.mark.parametrize("submission_type", ["slurm", "shell"])
def test_run_evaluation_uses_prepared_templates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    submission_type: str,
) -> None:
    """run_evaluation renders and submits using templates already in the study dir."""
    harness_dir = tmp_path / "harness"
    harness_dir.mkdir()
    _write_single_template_harness(harness_dir, submission_type)
    _write_evaluation_templates(harness_dir, submission_type)
    monkeypatch.chdir(harness_dir)
    harness = HarnessStudy(
        rundir="./runs",
        template_dir=".",
        cp_file="cp_files.txt",
        submission_type=submission_type,
        dryrun=True,
    )
    harness.run_study(harness.load_hyperparameters("hyperparameters.csv")[0])

    calls: list[str] = []
    monkeypatch.setattr("os.system", lambda cmd: calls.append(cmd) or 0)

    study_dir = harness_dir / "runs" / "study_001"
    checkpoint = study_dir / "study001_modelState_epoch0100.pth"
    checkpoint.write_text("weights\n")

    # dryrun prints instead of submitting, so temporarily disable it to check
    # the submit command path while still not touching a scheduler.
    harness.DRYRUN = False
    submission = harness.run_evaluation(str(study_dir), str(checkpoint))

    stem = "study001_modelState_epoch0100"
    config = HarnessStudy.EVALUATION_SYSTEMS[submission_type]
    assert submission == f"study001_evaluation_{stem}.{config['ext']}"
    # Rendered input contains the absolute checkpoint path.
    input_data = (study_dir / f"study001_evaluation_{stem}.input").read_text()
    assert str(checkpoint.resolve()) in input_data
    # Submission runs from within the study dir with the eval submit command.
    assert len(calls) == 1
    assert config["submit"] in calls[0]
    assert str(study_dir) in calls[0]
    # The caller's working directory is left unchanged.
    assert Path.cwd() == harness_dir


def test_run_evaluation_renders_on_demand_for_old_study(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A study dir lacking eval templates gets them rendered from the harness CSV."""
    harness_dir = tmp_path / "harness"
    harness_dir.mkdir()
    _write_single_template_harness(harness_dir, "slurm")
    _write_evaluation_templates(harness_dir, "slurm")
    monkeypatch.chdir(harness_dir)
    harness = HarnessStudy(
        rundir="./runs",
        template_dir=".",
        cp_file="cp_files.txt",
        submission_type="slurm",
        dryrun=True,
    )

    # Simulate an OLD study directory: exists, has a checkpoint, but no
    # evaluation templates or evaluator copied in.
    study_dir = harness_dir / "runs" / "study_001"
    study_dir.mkdir(parents=True)
    checkpoint = study_dir / "study001_modelState_epoch0050.pth"
    checkpoint.write_text("weights\n")
    assert not (study_dir / "evaluation_input.tmpl").exists()

    study_row = harness.load_hyperparameters("hyperparameters.csv")[0]
    submission = harness.run_evaluation(str(study_dir), str(checkpoint), study=study_row)

    stem = "study001_modelState_epoch0050"
    # Templates were rendered on demand (CSV key substituted, late-bound kept).
    eval_tmpl = (study_dir / "evaluation_input.tmpl").read_text()
    assert "<CHECKPOINT>" in eval_tmpl
    assert "<STEM>" in eval_tmpl
    # The evaluator listed in cp_files.txt was copied in.
    assert (study_dir / "train.py").exists()
    # Checkpoint-specific artifacts were written with CSV keys resolved.
    input_data = (study_dir / f"study001_evaluation_{stem}.input").read_text()
    assert f"testing_001_{stem}_0.001.csv" in input_data
    assert submission == f"study001_evaluation_{stem}.slurm"


def test_run_evaluation_distinguishes_ema_checkpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ordinary and EMA checkpoints produce distinct, non-colliding artifacts."""
    harness_dir = tmp_path / "harness"
    harness_dir.mkdir()
    _write_single_template_harness(harness_dir, "slurm")
    _write_evaluation_templates(harness_dir, "slurm")
    monkeypatch.chdir(harness_dir)
    harness = HarnessStudy(
        rundir="./runs",
        template_dir=".",
        cp_file="cp_files.txt",
        submission_type="slurm",
        dryrun=True,
    )
    harness.run_study(harness.load_hyperparameters("hyperparameters.csv")[0])
    study_dir = harness_dir / "runs" / "study_001"

    ordinary = study_dir / "study001_modelState_epoch0100.pth"
    ema = study_dir / "study001_modelState_epoch0100_ema.pth"
    ordinary.write_text("w\n")
    ema.write_text("w\n")

    ordinary_submit = harness.run_evaluation(str(study_dir), str(ordinary))
    ema_submit = harness.run_evaluation(str(study_dir), str(ema))

    assert ordinary_submit != ema_submit
    assert ordinary_submit == "study001_evaluation_study001_modelState_epoch0100.slurm"
    assert ema_submit == "study001_evaluation_study001_modelState_epoch0100_ema.slurm"


def test_run_evaluation_returns_none_when_not_configured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_evaluation on a harness without eval templates returns None."""
    harness_dir = tmp_path / "harness"
    harness_dir.mkdir()
    _write_single_template_harness(harness_dir, "slurm")  # no eval templates
    monkeypatch.chdir(harness_dir)
    harness = HarnessStudy(
        rundir="./runs",
        template_dir=".",
        cp_file="cp_files.txt",
        submission_type="slurm",
        dryrun=True,
    )
    study_dir = harness_dir / "runs" / "study_001"
    study_dir.mkdir(parents=True)
    checkpoint = study_dir / "study001_modelState_epoch0001.pth"
    checkpoint.write_text("w\n")

    assert harness.run_evaluation(str(study_dir), str(checkpoint)) is None
