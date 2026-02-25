# OpenVLA-OFT 在 FREE 仿真基准测试中的表现

## 相关文件

评估

*   `experiments/robot/libero/` ：LIBERO 评估文件
    *   `run_libero_eval.py` ：免费评估脚本
    *   `libero_utils.py` 评估工具
*   `experiments/robot/` ：通用评估工具文件
    *   `openvla_utils.py` 专用评估工具
    *   `robot_utils.py` ：其他评估工具

训练

*   `vla-scripts/finetune.py` ：VLA 微调脚本

## 设置

设置 conda 环境（请参阅 [SETUP.md](SETUP.md) 中的说明）。

克隆并安装 [LIBERO 软件仓库](https://github.com/Lifelong-Robot-Learning/LIBERO)及所需软件包：

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
pip install -e LIBERO
pip install -r experiments/robot/libero/libero_requirements.txt  # From openvla-oft base dir
```

（可选，如果您计划启动训练）要下载我们在微调实验中使用的 [LIBERO 数据集](https://huggingface.co/datasets/openvla/modified_libero_rlds) ，请运行以下命令。这将下载 LIBERO-Spatial、LIBERO-Object、LIBERO-Goal 和 LIBERO-10 数据集，格式为 RLDS（总计约 10 GB）。您可以使用这些数据集来微调 OpenVLA 或训练其他方法。由于我们在下方提供了预训练的 OpenVLA-OFT 检查点，因此此步骤是可选的。请注意，这些数据集与原始 OpenVLA 项目中使用的数据集相同。如有需要，请参阅 [此处](https://github.com/openvla/openvla?tab=readme-ov-file#libero-setup)了解如何下载原始的非 RLDS 数据集的详细信息。

```bash
git clone git@hf.co:datasets/openvla/modified_libero_rlds
```

## 启动 LIBERO 评估

我们使用基于 LoRa (r=32) 的 OFT 算法，在四个 LIBERO 任务套件（LIBERO-Spatial、LIBERO-Object、LIBERO-Goal 和 LIBERO-10（也称为 LIBERO-Long））上对 OpenVLA 进行了微调。在论文的初始版本中，我们为每个 LIBERO 任务套件独立训练了一个检查点。在论文的更新版本中，我们进行了一项额外的实验，即在所有四个任务套件上训练一个统一的策略（该实验的结果见附录中的“附加实验”部分）。总体而言，针对特定任务的策略和统一策略的结果相当：在四个任务套件上的平均成功率分别为 97.1% 和 96.8%。

以下是 LIBERO 的四个独立训练的 OpenVLA-OFT 检查点：

*   [moojink/openvla-7b-oft-finetuned-libero-spatial](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-spatial)
*   [moojink/openvla-7b-oft-finetuned-libero-object](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-object)
*   [moojink/openvla-7b-oft-finetuned-libero-目标](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-goal)
*   [moojink/openvla-7b-oft-finetuned-libero-10](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-10)

以下是使用全部四个任务套件进行训练的 OpenVLA-OFT 检查点：

*   [moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10](https://huggingface.co/moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10)

要使用独立训练的检查点之一开始评估，请运行以下命令之一。每个命令都会自动下载上面列出的相应检查点。您可以设置 `TRANSFORMERS_CACHE` 和 `HF_HOME` 环境变量来更改检查点文件的缓存位置。

```bash
# Launch LIBERO-Spatial evals
python experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-spatial \
  --task_suite_name libero_spatial

# Launch LIBERO-Object evals
python experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-object \
  --task_suite_name libero_object

# Launch LIBERO-Goal evals
python experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-goal \
  --task_suite_name libero_goal

# Launch LIBERO-10 (LIBERO-Long) evals
python experiments/robot/libero/run_libero_eval.py \
  --pretrained_checkpoint moojink/openvla-7b-oft-finetuned-libero-10 \
  --task_suite_name libero_10
```

要评估在所有四个任务套件上训练的策略，只需将上述命令中的 `--pretrained_checkpoint` 替换为 `moojink/openvla-7b-oft-finetuned-libero-spatial-object-goal-10` 。

笔记：

*   评估脚本默认运行 500 次试验（10 个任务，每个任务 50 个回合）。您可以通过设置 `--num_trials_per_task` 来修改每个任务的试验次数。您还可以通过 `--seed` 来更改随机种子。脚本中还有其他参数；我们已将它们设置为与上述 OpenVLA-OFT 检查点兼容的默认值。
*   **注意：设置 `--center_crop True` 很重要** ，因为我们使用随机裁剪增强对 OpenVLA 进行了微调（我们在每个训练样本中随机裁剪出 90% 的面积，因此在测试时，我们只需取中心 90% 的裁剪区域）。
*   评估脚本会将结果记录在本地。您还可以通过设置 `--use_wandb True` 并指定 `--wandb_project <PROJECT>` 和 `--wandb_entity <ENTITY>` 将结果记录在 Weights & Biases 中。
*   本文报告的结果是使用 **Python 3.10.14、PyTorch 2.2.0 和我们[自定义的 transformers v4.40.1 分支](https://github.com/moojink/transformers-openvla-oft.git)**获得的。 在 **NVIDIA A100 GPU** 上，使用三个随机种子进行测试，结果取平均值。请尽可能使用这些软件包版本。请注意，如果您使用 A100 以外的 GPU，结果可能会略有不同。如果差异较大，请在 GitHub 上提交 issue，我们会进行调查。

## 在 LIBERO 数据集上进行微调

首先，下载上面“设置”部分提到的 LIBERO 数据集： `libero_spatial_no_noops` 、 `libero_object_no_noops` 、 `libero_goal_no_noops` 、 `libero_10_no_noops` 。（ `"_no_noops"` 表示没有空操作，即过滤掉接近零操作的训练样本）。

然后，使用以下 OFT 配置运行微调脚本，并将第一行中的 `X` 替换为 GPU 的数量。以下命令使用我们在论文中使用的超参数对 LIBERO-Spatial 进行微调。这里，每个 GPU 的批处理大小为 8 将需要约 62 GB 显存，而每个 GPU 的批处理大小为 1 将需要约 25 GB 显存。

```bash
torchrun --standalone --nnodes 1 --nproc-per-node X vla-scripts/finetune.py \
  --vla_path openvla/openvla-7b \
  --data_root_dir /PATH/TO/RLDS/DATASETS/DIR/ \
  --dataset_name libero_spatial_no_noops \
  --run_root_dir /YOUR/CHECKPOINTS/AND/LOG/DIR/ \
  --use_l1_regression True \
  --use_diffusion False \
  --use_film False \
  --num_images_in_input 2 \
  --use_proprio True \
  --batch_size 8 \
  --learning_rate 5e-4 \
  --num_steps_before_decay 100000 \
  --max_steps 150005 \
  --save_freq 10000 \
  --save_latest_checkpoint_only False \
  --image_aug True \
  --lora_rank 32 \
  --wandb_entity "YOUR_WANDB_ENTITY" \
  --wandb_project "YOUR_WANDB_PROJECT" \
  --run_id_note parallel_dec--8_acts_chunk--continuous_acts--L1_regression--3rd_person_img--wrist_img--proprio_state
```

如果 `X = 8` 并且评估了 150K 步检查点，则上述训练命令应该可以重现我们的 OpenVLA-OFT 结果。

你可以将 `libero_spatial_no_noops` 替换为 `libero_object_no_noops` 、 `libero_goal_no_noops` 或 `libero_10_no_noops` 。你还可以修改其他参数——例如，如果你只想使用第三人称相机的一张输入图像进行训练，并禁用 proprio 状态输入，你可以设置 `--num_images_in_input 1` 和 `--use_proprio False` 。

一般来说，我们建议进行微调，直到训练 L1 损失低于 0.01 并开始趋于平稳（使用上述配置，在 LIBERO-Spatial 数据集上，经过 15 万次梯度迭代后，L1 损失应达到约 0.006，并在 10 万次迭代后进行 10 倍 LR 衰减）。然而，仅在 LIBERO-Goal 数据集上，我们发现 5 万次迭代的检查点（L1 损失约为 0.02）表现最佳，原因不明。但对于所有其他任务集，我们发现 15 万次迭代的检查点表现最佳。

请务必使用与训练策略相同的设备/GPU 进行测试！否则，性能可能会大幅下降。如果您将 LoRA 权重合并到用于测试的下游设备上的基础模型中（例如，如果您在 H100 上训练，然后在 A100 上合并权重，最后在 A100 上进行测试），则可以避免性能下降。您可以参考我们的脚本 [vla-scripts/merge\_lora\_weights\_and\_save.py](vla-scripts/merge_lora_weights_and_save.py) ，该脚本用于离线将 LoRA 适配器合并到基础模型中。如果您在微调期间已经将 LoRA 权重合并到 OpenVLA 基础模型中，也没关系；只要您仍然拥有 LoRA 适配器，就可以随时重新下载基础模型并再次合并（ `merge_lora_weights_and_save.py` 将为您处理此操作）。

如果您遇到任何问题，请在 GitHub 上创建一个新的 issue。如果您在 2 个工作日内没有收到回复，请发送电子邮件至 Moo Jin Kim（ [moojink@cs.stanford.edu](mailto:moojink@cs.stanford.edu) ）让他注意到该问题。