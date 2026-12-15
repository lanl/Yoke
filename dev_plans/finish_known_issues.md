# Finish the Known Issues from the Skills Work

**Status: complete (2026-12-15).** All seven steps are done. Full suite: 933
passed. The one failure that was already there (a stale pointer to the deleted
`dev_plans/lr_scheduler_continuation_bug.md`) was fixed by citing PR #120. Changes from the plan: none in substance. Only blocks with an
over-long line were reflowed in `AGENTS.md`, and existing ruff issues in
`epoch/loderunner.py` were left alone.

## Goal

Close the open items in `dev_plans/known_issues_from_skills_work.md` (issues
1–6 and 10), update the skill notes that warn about them, and mark both
`known_issues_from_skills_work.md` and `agent_skills_phase2.md` complete. The
phase 2 rehearsals were done by the user on a SLURM machine, so phase 2 needs
only a status update.

## Decisions (from the user, 2026-12-15)

- Issue 4: `HarnessStudy` appends `--submissionType <type>` to the rendered
  training input.
- Issue 5: fix the docs only. Submission templates keep plain `<KEY>`
  substitution.
- Issue 6: reflow `AGENTS.md` to 89 columns, except where that is very
  unnatural (tables, code blocks, long paths in backticks).
- Both plan files are kept and marked complete, not deleted.

## Changes, in order

### 1. Diffusion training steps use `in_vars`/`out_vars` (issue 1)

- `src/yoke/utils/training/datastep/diff_loderunner.py`: in
  `train_diffusion_loderunner_datastep` and
  `train_DDP_diffusion_loderunner_datastep`, remove the hard-coded
  `vars = torch.tensor([0..7])` and pass `in_vars.to(device)` /
  `out_vars.to(device)` to the model, as the two eval steps already do.
- The only user, `ch_DDP_diffLDR`, passes `range(len(CHANNEL_LIST))`, so with
  8 channels its behaviour is unchanged.
- Tests (`tests/utils/training/datastep/test_diff_loderunner_datastep.py`):
  the existing assertion that the train step uses `arange(8)` becomes an
  assertion that the passed vars reach the model. Add a case with a
  non-default subset (for example `[1, 3]`) for both train steps.
- Not in scope, listed for later: `train_scheduled_loderunner_datastep` and
  `eval_scheduled_loderunner_datastep` (`datastep/loderunner.py:124`, `:737`)
  also hard-code 0–7, but they take no `in_vars` argument, so that is a
  design limit, not this bug. The skill docs already note it.

### 2. Non-DDP 2-frame eval datasteps (issue 2)

- `src/yoke/utils/training/datastep/loderunner.py`: add
  `eval_loderunner_2frame_datastep` and `eval_loderunner_2frame_lp_datastep`.
  They are the single-process versions of the existing DDP 2-frame eval steps:
  unpack `(input_frames, end_img, lead_times)`, cast `lead_times` to float32,
  and run the forward pass under `no_grad`. The per-sample loss is
  `mean(dim=[1, 2, 3])` for the elementwise loss and `mean(dim=1)` for the
  `(B, C)` LpLoss. They have no gather step. The signature matches
  `eval_loderunner_datastep`: `(data, model, loss_fn, device, channel_map)`.
- `src/yoke/utils/training/epoch/loderunner.py`: import both functions, add
  them to `__all__`, and point the `"eval"` entries of `pli_2frame` and
  `pli_2frame_lp` at them.
- Tests: datastep shape/value tests in `test_loderunner_datastep.py` (a stub
  model receiving a 5-D input, and an LpLoss-shaped loss), plus a
  `DATASTEP_FN` check and an `eval_loderunner_epoch(..., dataset="pli_2frame")`
  run in `test_loderunner_epoch.py`.
- Skills: add the two rows to `skills/shared/batch_contracts.md` (the skills
  CI test requires them), and remove the caveat in "The `DATASTEP_FN` table"
  and the "Gotchas" note in
  `skills/yoke-new-training-step/reference/datastep_epoch_anatomy.md`.

### 3. Remove debug prints (issue 3)

- Delete `print(...)` at `datastep/loderunner.py:265`
  (`train_DDP_loderunner_datastep_cylex`) and the second one found at `:850`
  (`eval_DDP_loderunner_datastep_cylex`, "starting in
  eval_DDP_loderunner_datastep"). No logger replacement, because neither line
  carries useful information.

### 4. Shell studies keep their submission type on continuation (issue 4)

- `src/yoke/harnesses/base.py`: a small private helper
  `_with_submission_type(rendered: str) -> str` that returns `rendered` with
  `--submissionType\n<type>\n` appended (one argument per line, as the input
  files use with `fromfile_prefix_chars="@"`), unless `--submissionType`
  already appears. It is called on the rendered input in
  `generate_initial_inputs` (START.input) and `generate_tmpl_inputs` (the
  study's `training_input.tmpl`). `continuation_setup` copies that template,
  so every restart input carries the type.
- It is safe for all 21 harnesses: every train script calls
  `yoke.helpers.cli.add_default_args`, which declares `--submissionType`.
  Slurm studies get an explicit `--submissionType slurm`, which matches the
  current default.
- Tests (`tests/harnesses/test_base.py`): for both `shell` and `slurm`,
  `run_study` with `--dryrun` writes the flag into START.input and the study
  template, and a restart input made by `continuation_setup` keeps it. A
  template that already sets the flag is not given a second one. A parse
  test: `cli.add_default_args` plus `@START.input` yields
  `args.submissionType == "shell"`.
- Skills: update the "Submission template" section of
  `skills/yoke-new-harness/reference/study_csv_and_templates.md`, step 5 of
  `skills/yoke-new-harness/SKILL.md` (line ~108), and the issue-4 note in
  `skills/yoke-run-doctor/reference/failure_signatures.md:137`. Each says
  the type is now carried automatically, and that studies created before
  this fix still need the manual line.

### 5. Epoch functions tolerate `LRsched=None` (issue 10)

- Guard the per-batch `LRsched.step()` with `if LRsched is not None:` in all
  eight call sites: `epoch/array_output.py:165`, `diff_loderunner.py:196`,
  `loderunner.py:248, 346, 515, 755`, `lsc_policy.py:110`, and
  `lsc_reward.py:77`. Change the annotations to
  `torch.optim.lr_scheduler._LRScheduler | None` and note in each docstring
  that `None` means "no scheduler".
- Tests: one `LRsched=None` run each for `train_DDP_array_epoch` and
  `train_DDP_loderunner_epoch`, in the existing epoch test files, using their
  existing fixtures. The other six guards are covered by review only.
- Skills: `batch_contracts.md` "`LRsched.step()` is called after every
  training batch" gains "(skipped when `LRsched` is `None`)". The anatomy
  file's epoch recipe says the same.

### 6. AGENTS.md: correct the wording and reflow (issues 5, 6)

- §4 "A submission template ..." and §5 "single template per artifact with
  conditional blocks": state that `# <<optional:KEY>>` blocks work in
  `training_input.tmpl` and the evaluation templates, while the submission
  script gets plain `<KEY>` substitution and is the same for first launch and
  continuation (only `<INPUTFILE>`/`<epochIDX>` change). §4 step 2, "honoring
  the optional blocks", is reworded the same way.
- §4 continuation: mention that the submission type is carried in the
  rendered input (issue 4).
- Reflow the prose to ≤89 columns. Tables, code blocks, and the layout tree
  stay as they are wherever wrapping would be unnatural. No other content
  changes.

### 7. Mark the plans complete

- `known_issues_from_skills_work.md`: mark issues 1–6 and 10 "FIXED
  2026-12-15", each with a short fix line as for 7–11. Add a status line at
  the top: all issues are closed.
- `agent_skills_phase2.md`: add a "Status: complete (2026-12-15)" line, and
  record under "Implementation status" that step 11 (rehearsals) was done by
  the user on the SLURM machine.
- This plan file is marked complete the same way when the work is done.

## Verification

- Python: `./.venv/bin/python -m pytest -Werror` (full suite, including
  `tests/skills`, which checks the skill docs against the code).
- Lint: `./.venv/bin/ruff check`, `ruff check --preview`, and
  `ruff format --check --diff` on the changed files.
- `AGENTS.md`: a line-length count before and after, plus a `git diff
  --word-diff` read-through to confirm that only wrapping changed outside §4
  and §5.
- Not verified: shell-study continuation end to end (it would run real
  training). It is covered by the rendering and parse tests above. Also not
  verified: GPU and cluster behaviour.
