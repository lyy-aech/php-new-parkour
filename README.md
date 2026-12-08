# PHP_new · Unitree G1 深度视觉跑酷

这个项目用一个 SuperMimic 地形教师学习五类动作，再将教师蒸馏到根据深度图、本体感知和速度指令行动的学生。公开版本提供热启动权重、统一教师、学生检查点和对应的 ONNX 模型，支持在 MuJoCo 回放策略，或在 Linux/NVIDIA 工作站上重新训练。

## 获取代码和模型

以下 Bash 命令从仓库根目录运行。原实验使用 Ubuntu 22.04、Python 3.11 和支持 CUDA 12.8 的 NVIDIA 驱动。克隆时需要取回 Holosoma 子模块，MuJoCo 和 Isaac Sim 会用到其中的 G1 机器人模型。

```bash
git clone --recurse-submodules https://github.com/lyy-aech/php-new-parkour.git
cd php-new-parkour
python3 scripts/download_assets.py php-new --destination .
```

下载器校验压缩包和每个文件的 SHA-256。已有模型可运行 `python3 scripts/download_assets.py php-new --destination . --verify` 复查。[模型发布页](https://github.com/lyy-aech/php-new-parkour/releases/tag/v1.0.0)

| 文件 | 用途 |
| --- | --- |
| `weights/init_80000.pt` | 五技能教师训练的起点，含世界模型、策略和 critic |
| `weights/teacher_30000.pt` | 本次五技能训练完成的教师，可直接用于蒸馏和评估 |
| `weights/model_11500.pt` | 学生第 11,500 次迭代的检查点，含训练配置和优化器状态 |
| `weights/model_11500/{depth_backbone,student}.onnx` | 同一学生导出的深度编码器与策略 |

## 在 MuJoCo 跑一次 35 cm 台阶

教师和 MuJoCo 回放共用一个环境。回放使用 EGL 渲染深度相机，录制 MP4 还需系统提供 FFmpeg。

```bash
python3.11 -m venv .venv-mj
.venv-mj/bin/python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
.venv-mj/bin/python -m pip install -e ./supermimic_parkour onnx==1.23.2 numpy==2.4.6 trimesh==5.2.1
mkdir -p outputs
OMP_NUM_THREADS=2 .venv-mj/bin/python tools/mujoco_video/record_stage2_student.py \
  --bundle-dir weights/model_11500 --eval-only --scenarios 02_low_step \
  --seed 123 --max-attempts 1 --eval-output outputs/step35.json
```

终端会输出该次尝试的成功数、登上障碍和通过障碍的判定。去掉 `--scenarios 02_low_step` 可运行全部七种场景。用 `--output-dir outputs/videos` 替换 `--eval-only` 可录制视频。

## 准备五技能训练数据

```bash
bash scripts/prepare_motions.sh
```

脚本从 PHP 官方发布页下载、校验 296 组动作与地形文件，并为两个训练框架建立目录映射。平地移动、低速和高速台阶、低速和高速攀爬分别有 100、56、60、40、40 组。[数据来源与格式](wbt_training/README.md#example-motionterrain-datasets)

## 阶段一 · 训练和评估统一教师

原训练用一张 48 GiB 显存的 GPU，从提供的 80k 权重开始，进行 30,000 次五技能训练。先完成上面的 MuJoCo 环境安装和数据准备。

```bash
.venv-mj/bin/python supermimic_parkour/scripts/train_php_supermimic.py \
  --device cuda:0 --dataset-dir data/teacher --log_dir outputs/teacher \
  --skills Locomotion Low-Step High-Step Low-Climb High-Climb \
  --init-from weights/init_80000.pt --terrain-field --scan-embed-dim 64 \
  --num_envs 2048 --ccd-iterations 100 --seed 0 --iterations 30000 \
  --perturb-xy 0.06 --perturb-z 0.05 --perturb-tilt 0.03 --perturb-yaw 0.35 \
  --lr 1.5e-4 --wm-lr 2e-4 --lr_decay_iters 45000 \
  --wm_batch 1024 --wm_batches 10 --pi_batch 2048 --wm_only_iters 300 \
  --wm-ready-err 0.08 --ckpt_every 2000 --log_every 50

.venv-mj/bin/python supermimic_parkour/scripts/evaluate_php_supermimic.py \
  --checkpoint weights/teacher_30000.pt --dataset-dir data/teacher \
  --device cuda:0 --num-envs 64 --scan-mode scene --seed 123 \
  --perturb-xy 0.06 --perturb-z 0.05 --perturb-tilt 0.03 --perturb-yaw 0.35 \
  --output outputs/teacher_eval.json
```

评估自己训练的教师时，将 `--checkpoint` 设为 `outputs/teacher/ckpt_030000.pt`。

## 阶段二 · 蒸馏深度学生并在 Isaac Sim 评估

在 Linux/NVIDIA 工作站安装独立的 Isaac Sim 5.1、Isaac Lab 2.3 和 PyTorch 2.7 环境。安装脚本需要 Git、curl、CMake、gcc、g++，并会复用已校验的动作数据。双卡训练命令使用原实验的每进程环境数和迭代上限，发布权重对应第 11,500 次迭代。

```bash
ENV_NAME=php bash setup_server.sh
export TEACHER_CHECKPOINT="$PWD/weights/teacher_30000.pt"
bash wbt_training/training_runs/run_supermimic_distill.sh --check
CUDA_VISIBLE_DEVICES=0,1 NGPUS=2 NUM_ENVS=4096 ITERATIONS=20000 \
  bash wbt_training/training_runs/run_supermimic_distill.sh

CHECKPOINT="$PWD/weights/model_11500.pt" MODE=single_step_35 SPEED_MODE=low \
  NUM_ENVS=24 SEED=123 bash wbt_training/training_runs/eval_parkour_course.sh
```

用自己训练的教师时，将 `TEACHER_CHECKPOINT` 指向其 30k 检查点。赛道支持 `single_step_35`、`single_climb_76` 和 `multi_course`。导出自己训练的学生参见[导出 ONNX](wbt_training/README.md#export-to-onnx)。

## 来源

本项目基于 Wu 等人的 *Perceptive Humanoid Parkour: Chaining Dynamic Human Skills via Motion Matching*，并沿用其动作数据、Holosoma 后端和 G1 机器人资源。[上游仓库](https://github.com/amazon-far/php_parkour) · [论文](https://arxiv.org/abs/2602.15827)

SuperMimic 训练代码及机器人资源的来源和许可分别列于模块内。[SuperMimic 说明](supermimic_parkour/NOTICE) · [G1 资源许可](supermimic_parkour/supermimic_parkour/assets/g1/LICENSE) · [项目许可](LICENSE)
