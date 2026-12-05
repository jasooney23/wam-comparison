# Experiment based on: visual-augmentation-simple

Implementation
Observability changes:
Vector input gets velocities only
Image input gets positions only
No frame stack

Test WM three ways
Vector only, image only, vector+image

Same generative architecture as previous (encode-predict-decode); same training
Pretrain on in-dist parameterizations of cartpole env with parameterized physics

Agent, env, etc. remains the same
Train on in-dist env
Eval on OOD env

Evaluation
Compare agent control performance across all three models.
Score reconstruction and prediction with MAE for cart velocity and pole angular velocity, and pixel MSE for images scaled to 0-1. Each model is scored on its own outputs.
