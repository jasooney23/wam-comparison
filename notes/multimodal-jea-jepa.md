# Training joint-embedding models with multiple modalities

Selected primary papers, checked 2 December 2026. Here, a joint-embedding architecture (JEA) aligns representations of paired views. A joint-embedding predictive architecture (JEPA) trains a model to predict a target embedding from a context. The same paper can use both losses. The context can be a single sensor, several fused sensors, or a fused history with actions.

## Paired observations as training views

| Work | What the model learns |
| --- | --- |
| Contrastive Multiview Coding (2019 preprint) | Aligns views of the same scene using mismatched scenes as negatives. The RGB-D experiments include color, depth, and derived surface normals. The paper varies the number of training views and evaluates the resulting features on semantic segmentation. [Paper](https://arxiv.org/abs/1906.05849) |
| CLIP (ICML 2021) | Separate image and text encoders learn to match paired images and captions against mismatched pairs. [Paper](https://proceedings.mlr.press/v139/radford21a.html) |
| ImageBind (CVPR 2023) | Uses image-paired training to align images, text, audio, depth, thermal, and IMU in one space. A shared image anchor removes the need for training pairs between every pair of modalities. [Paper](https://arxiv.org/abs/2305.05665) |
| Sparsh-X (2025) | Fuses tactile images, contact audio, accelerometer readings, and pressure using bottleneck tokens. A student matches teacher prototype distributions across masked multisensor views. [Paper, §3](https://arxiv.org/html/2506.14754#S3) |

## Predicting embeddings across modalities or from fused context

| Work | Context and target |
| --- | --- |
| TI-JEPA (2025 preprint) | Masked image plus caption → embeddings of missing image patches. Text enters the predictor through cross-attention. [Paper, §3](https://arxiv.org/html/2503.06380#S3) |
| M3-JEPA (ICML 2025) | Uses a multi-gate mixture-of-experts predictor with contrastive and regularization losses for vision–language and audio–language alignment. [Paper](https://proceedings.mlr.press/v267/lei25b.html) |
| OSKAR (OpenReview manuscript) | Fuses visible video, skeleton, and text tokens, then predicts masked tokens in the corresponding modality-specific teacher embedding spaces. [Paper](https://openreview.net/pdf?id=LWuhOoHpo5) |
| VL-JEPA (ICLR 2026) | Image or video plus a text query → embedding of the target text, such as an answer. The query conditions the predictor, and a text decoder can turn predicted embeddings into readable output. [Paper](https://openreview.net/pdf?id=tjimrqc2BU) |
| Le MuMo JEPA (2026) | RGB plus aligned LiDAR depth or thermal imagery → a joint embedding. Modality-specific patch stems feed a shared transformer with learnable fusion tokens. The objective aligns augmented views and uses SIGReg to avoid collapse. The evaluation uses frozen perception probes. [Paper, §§3–4](https://arxiv.org/html/2603.24327) |
| MJEPA (2026) | One shared encoder handles audio, video, and concatenated audio–video. Within each input type it predicts masked token embeddings. Across input types it predicts pooled embeddings in all six directed combinations. [Paper, §4](https://arxiv.org/html/2606.25225#S4) [Training code](https://github.com/facebookresearch/MJEPA) |
| AV-JEPA (2026 preprint) | Audio-only or video-only local views match a target formed from global views containing both audio and video. Uses a shared early-fusion transformer and SIGReg, with no contrastive negatives. [Paper](https://arxiv.org/html/2607.15295) |
| Kepler-Encoder-v0.1 (2026 preprint) | Holds out one of vision, motor state, or end-effector signals (including force/torque). The other two predict its teacher embedding. Vision-only probes at evaluation measure how much robot state can be read out of the learned feature. [Paper, §§3 and 5](https://arxiv.org/html/2607.13522v1) |
| JEP-AV (November 2026 preprint) | A shared transformer processes audio, video, or both. It predicts teacher prototype assignments within and across modalities at token and 500 ms chunk levels. The paper also trains a separate autoregressive world model over those features for planning toward visual or sound goals. [Paper](https://arxiv.org/abs/2611.37579) |

## Predicting the future for control

| Work | Inputs, targets, and evidence |
| --- | --- |
| DINO-WM (ICML 2025) | Conditions a latent predictor on actions and uses frozen DINOv2 visual features. When proprioception is available, the released implementation concatenates it with visual features and predicts both embedding slices. [Paper](https://proceedings.mlr.press/v267/zhou25t.html) [Implementation](https://github.com/gaoyuezhou/dino_wm/blob/main/models/visual_world_model.py#L205-L223) |
| V-JEPA 2-AC (2025) | The post-trained predictor takes visual latents, end-effector state and action tokens, and predicts future visual embeddings. The visual encoder is frozen in this stage. [Paper](https://arxiv.org/html/2506.09985) |
| *What Drives Success in Physical Planning with Joint-Embedding Predictive World Models?* (TMLR 2026) | Fuses frozen visual features with learned proprioceptive features and conditions on actions. Uses separate losses on future vision and proprioception embeddings. The authors report improved planning in their proprioception ablation. The DROID-to-RoboCasa transfer uses vision alone because the proprioceptive spaces differ. [Paper, §§3 and 5](https://arxiv.org/html/2512.24497) [Journal version](https://openreview.net/pdf?id=cHZn5Gdh8e) |
| Visuo-Tactile World Models (2026) | Fuses camera and fingertip sensor tokens and uses actions to predict the next embedding of each stream. It uses a frozen pretrained vision encoder and fine-tunes a pretrained tactile encoder. [Paper, §3.2 and Appendix B](https://arxiv.org/html/2602.06001) |
| ContactWorld (2026 preprint) | Trains action-conditioned prediction of fused future vision and touch embeddings. In simulation across 12 contact tasks, adding tactile force fields to point-cloud observations raised average planning success from 32.1% to 36.1%. Adding image-like tactile RGB or depth to the same point-cloud inputs reduced it. The paper also reports 900 physical trials across two robots. [Paper, §§III–V](https://arxiv.org/html/2606.13877v3) |
| τ (2026 preprint) | Uses current touch and subsequent actions to predict the change in future visual features. This is a training objective for a touch-augmented policy. The prediction branch is omitted at inference. [Paper](https://arxiv.org/html/2607.24485v1) |
| AquaJEPA (2026 preprint) | Fuses camera, sonar, and proprioception with validity masks. Thruster commands condition prediction of the future fused embedding. The paper compares sensor configurations in simulation. [Paper](https://arxiv.org/html/2607.29393v2) |
| JEPLO (2026 preprint) | Encodes LiDAR-derived depth and proprioceptive histories separately, fuses them in a recurrent state, and uses action-conditioned heads to predict embeddings of both streams for legged locomotion. [Paper, §III](https://arxiv.org/html/2609.15770v1) |

## What carries over to image-plus-vector CartPole

Kepler is the closest precedent here for learning across images and low-dimensional state, and MJEPA provides a template for combining within-view and cross-view objectives. The physical-planning study is the closest comparison for giving a predictor both inputs at rollout time. ContactWorld tests a related question with touch, which can supply information absent from the visual stream. [Kepler](https://arxiv.org/html/2607.13522v1) [MJEPA](https://arxiv.org/html/2606.25225) [Physical-planning study](https://arxiv.org/html/2512.24497) [ContactWorld](https://arxiv.org/html/2606.13877v3)

For the question in the project notes, the literature supports testing two distinct effects. Compare image-only training with paired image–vector training while using the same image-only input at control time to measure the effect of the training signal. Compare with image-plus-vector input at control time to measure the value of access to the vector during planning. Keep the planner and evaluation fixed. If only some state variables are recoverable from the image stack, report that explicitly. It determines whether the vector supplies a second view of the same state or extra information. These are experiment implications from the surveyed designs. The selected papers do not establish that using two views of the same CartPole state improves control. [Project notes](../notes.md) [Kepler](https://arxiv.org/html/2607.13522v1) [Physical-planning study](https://arxiv.org/html/2512.24497)
