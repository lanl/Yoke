# LoRA fine-tuning for Yoke models (outline)

Started 2026-12-08. Status: **outline only**, not approved for implementation.
Motivated by the funded task "MCP service for agentic training and fine-tuning",
which names parameter-efficient fine-tuning (PEFT) alongside full fine-tuning.

## Goal

Let a Yoke harness fine-tune a pretrained model with **LoRA** (low-rank adaptation)
instead of updating every weight, selected by a flag, so that:

- the agent-driven fine-tune over Nomad (`nomad_yoke` `yoke_finetune_*` tools) can
  offer `method: full | lora` in its declarative spec;
- fine-tune outputs are small adapter files (MB, not ~4 GB per checkpoint);
- GPU memory drops (no gradients or AdamW state for frozen weights), which matters
  for the 327.6M-parameter LodeRunnerViT on Chicoma;
- small fine-tuning datasets (e.g. the 3-simulation Cylex sample) are less likely to
  overfit or erase what the model learned in pretraining.

"Automated" means the harness, spec, and agent skill choose sensible defaults
(targets, rank, learning rate), so a user only answers "full or LoRA?".

## Where it fits in Yoke today (verified by reading the source)

- Fine-tune start: `build_from_pretrained` loads `--pretrained_model` weights into a
  fresh model and returns no optimizer (`src/yoke/utils/builders.py:228`).
  This is the natural place to inject LoRA after the weights load.
- Default optimizer is AdamW over `model.parameters()`
  (`src/yoke/utils/builders.py:64`); it must take only trainable parameters.
- LodeRunnerViT (`src/yoke/models/vit/swin/bomberman.py:213`) is built from
  `nn.Linear` layers: attention `linear1` (QKV) and `linear2` (output projection)
  in `src/yoke/models/vit/swin/windowed_msa.py`, MLP layers in
  `src/yoke/models/vit/swin/encoder.py:27-29`, plus patch/unpatch and temporal
  fusion linears. Standard LoRA targets apply directly.
- Checkpoints come from `save_model_and_optimizer`
  (`src/yoke/utils/checkpointing.py:232`) and EMA weights from `utils/ema.py`.

## Design sketch

1. **`yoke.utils.lora` module** (pure PyTorch, no new dependency):
   - `LoRALinear(nn.Module)`: wraps a frozen `nn.Linear`, adds `B @ A` with rank
     `r`, scale `alpha / r`, optional dropout; `B` starts at zero so the wrapped
     model initially equals the base model exactly.
   - `apply_lora(model, targets, r, alpha, dropout) -> list[str]`: replace matching
     linears by module-name pattern, freeze everything else, return what changed.
   - `lora_state_dict(model)`, `load_lora(model, state)`, `merge_lora(model)`:
     save only adapter weights; fold `B @ A` back into the base weights to get a
     plain model of the original class.
   - Alternative: Hugging Face `peft` works on arbitrary `nn.Module`s via
     `target_modules`. It is a new dependency (needs approval) and adds a wrapper
     layer around Yoke's class-aware checkpoints; I lean toward the small in-house
     module, but this is an open question.
2. **Builder**: a `lora` option on `build_from_pretrained` (or a thin
   `build_lora_from_pretrained`) that loads the base, applies LoRA, and records
   the LoRA settings and base-checkpoint path plus hash.
3. **Optimizer and trainer**: build AdamW over `requires_grad` parameters only;
   check DDP and EMA behave with frozen parameters (EMA could track adapters only).
4. **Checkpoints**: continuation checkpoints keep working (full model + optimizer);
   a new adapter-only artifact holds LoRA weights, settings, and the base-model
   reference. A `merge` CLI writes a normal Yoke checkpoint, so existing evaluation
   and Nomad serving need no changes.
5. **CLI and harness**: `--finetune_method {full,lora}`, `--lora_rank`,
   `--lora_alpha`, `--lora_targets`, `--lora_dropout` in `helpers/cli.py`;
   enable in `ch_ldrViT_lsc_cyl` first. Recipe defaults: `r=8`, `alpha=16`,
   attention QKV and output projections, a higher learning rate than full
   fine-tuning (LoRA usually needs one; to be tuned).
6. **Agent and MCP side** (other repos, later): `method` and LoRA overrides in the
   `nomad_yoke` fine-tune spec and recipe validation; the Yoke fine-tune skill asks
   "full or LoRA?" and explains the trade-off; run card records the method; serving
   can load base + adapter, or the merged checkpoint.

## Steps (in order)

1. `yoke.utils.lora` + unit tests (zero-init equivalence, only adapters trainable,
   save/load round trip, merge equals unmerged output).
2. Builder, optimizer filter, and CLI flags; tests on a tiny LodeRunnerViT.
3. Adapter artifact + merge CLI; test that a merged model loads with existing code.
4. Enable in the `ch_ldrViT_lsc_cyl` harness; CPU preflight on the Cylex sample.
5. Comparison run (needs approval, GPU): full vs LoRA from the same base, same data;
   compare validation loss, memory, time, checkpoint size.
6. `nomad_yoke` spec/recipe and skill updates (separate plan).

## Verification

`pytest -Werror` and `ruff` in Yoke; CPU preflight through the harness; the step-5
comparison for whether LoRA is good enough on this model family.

## Open questions

- In-house LoRA module or the `peft` dependency?
- Which layers by default: attention only, or attention + MLP? (The literature
  says MLP targets help more on harder domain shifts; LSC to Cylex may be one.)
- Should patch-embedding / unpatch layers be fully trainable during LoRA runs,
  since a new dataset may change input statistics?
- Serve base + adapter (many variants cheaply) or merged checkpoints (simplest)?

## References

- Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", ICLR 2022.
  https://arxiv.org/abs/2106.09685 (the original method; read first).
- Aghajanyan, Zettlemoyer, Gupta, "Intrinsic Dimensionality Explains the
  Effectiveness of Language Model Fine-Tuning", 2020.
  https://arxiv.org/abs/2012.13255 (why low-rank updates suffice).
- Biderman et al., "LoRA Learns Less and Forgets Less", 2024.
  https://arxiv.org/abs/2405.09673 (LoRA vs full fine-tuning trade-offs; target
  choice; directly relevant to the step-5 comparison).
- Kalajdzievski, "A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA"
  (rsLoRA), 2023. https://arxiv.org/abs/2312.03732 (use `alpha / sqrt(r)` for
  higher ranks).
- Hayou, Ghosh, Yu, "LoRA+: Efficient Low Rank Adaptation of Large Models", 2024.
  https://arxiv.org/abs/2402.12354 (different learning rates for `A` and `B`).
- Liu et al., "DoRA: Weight-Decomposed Low-Rank Adaptation", ICML 2024.
  https://arxiv.org/abs/2402.09353 (a common LoRA variant; possible follow-up).
- Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs", 2023.
  https://arxiv.org/abs/2305.14314 (LoRA on a quantized base; memory savings).
- Houlsby et al., "Parameter-Efficient Transfer Learning for NLP", ICML 2019.
  https://arxiv.org/abs/1902.00751 (adapter layers, the main PEFT alternative).
- Chen et al., "AdaptFormer: Adapting Vision Transformers for Scalable Visual
  Recognition", NeurIPS 2022. https://arxiv.org/abs/2205.13535 (PEFT for ViTs).
- Lialin, Deshpande, Rumshisky, "Scaling Down to Scale Up: A Guide to
  Parameter-Efficient Fine-Tuning", 2023. https://arxiv.org/abs/2303.15647
  (survey of PEFT methods).
- Hugging Face PEFT library and LoRA guide.
  https://github.com/huggingface/peft and
  https://huggingface.co/docs/peft/main/en/conceptual_guides/lora
