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
reads metrics from its training stage and writes figures under the selected
world-model stage, in `figures/world-model` or `figures/agent`.

Open `plot_wm_results.ipynb` or `plot_agent_results.ipynb` to show the same
figures inline. Set `DATA_DIR` in the setup cell to read a different metrics
stage directory.
