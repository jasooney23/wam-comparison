# Experiment based on: visual-augmentation-simple

Implementation
Observability changes:
Vector input gets velocities only
Image input gets positions only
No frame stack

Test WM three ways
Vector only, image only, vector+image

Both world models pretrain on in-distribution CartPole physics.

Agent, env, etc. remains the same
Train on in-dist env
Eval on OOD env

## Select a world model

Set `type` under `[world_model]` in `config.toml` to `"generative"` or `"jepa"`.
Pretraining and agent training run vector, image, and combined modes for the
selected family. Use the same dataset for both families.

JEPA uses the same action-conditioned predictor architecture as the generative
model for each mode. The combined JEPA concatenates two 8-feature encodings.
The experiment sizes the JEPA encoders to match the corresponding generative
trainable parameter count within 1%. Run `inspect_world_models.py` to see the
counts. JEPA trains on next-embedding MSE with a SIGReg term weighted by
`world_model.sigreg_weight`. [LeWorldModel](https://arxiv.org/abs/2603.19312)

The default stage folders under `run.output` are `world-models` and `agents`
for generative runs, and `world-models-jepa` and `agents-jepa` for JEPA runs.

Compare out-of-distribution agent return across models. Generative diagnostics
report reconstruction and prediction errors using velocity MAE and pixel MSE.
JEPA diagnostics report latent prediction MSE, including rollout errors at the
positive horizons selected by `train_eval.horizon`.

## Plot training results

Run these commands from the repository root to save the figures as PNGs.

```powershell
uv run python src/experiments/multimodal-wm-compare/plot_wm_results.py
uv run python src/experiments/multimodal-wm-compare/plot_agent_results.py
```

Both scripts use the model family and `run.output` from `config.toml`. Pass an
experiment output root as the first argument to plot another run. Each script
reads metrics and saves figures directly in its training stage directory.
Agent figures show the metrics side by side in one row.

Open `plot_wm_results.ipynb` or `plot_agent_results.ipynb` to show the same
figures inline. Set `DATA_DIR` in the setup cell to read a different metrics
stage directory.

## Probe frozen world-model latents

Set the targets, rollout `horizon`, `linear_rank`, and `mlp_hidden_widths` under
`[world_model.probe]` in `config.toml`. The linear readout uses two affine
layers with the configured rank between them. The MLP uses ReLU hidden layers.
Velocity targets need the corresponding `environment.input_*` setting enabled
in the dataset. Each probe can predict every selected target from any of the
three world-model modalities.

Run these commands from this experiment directory to probe a pretrained model.
Use the same generation seed and dataset settings as pretraining. The generator
adds held-out rollout windows using the pretraining test physics ranges. If you
increase `horizon` beyond the windows already stored, generate a fresh dataset
with `--output` and point `pretrain.dataset` to it.

```powershell
uv run python generate_dataset.py
uv run python fit_probes.py
uv run python plot_probe_results.py
```

The probes fit to both encoded observations in each original training pair.
Evaluation starts with the encoded initial history at step 0 and applies one
recorded action to the frozen dynamics per future step. The plots report cart
and pole velocity MAE and image MSE on pixels scaled to [0, 1]. The weights and
metrics are saved in `probes/seed-*/<modality>/` under the world-model stage.
The `probes/` directory also holds `step_mean.png` and `step_seeds.png`. Use
`--world-model-dir` with the fitting and plotting scripts when the checkpoints
are in a custom stage directory.
