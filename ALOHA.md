# OpenVLA-OFT+ 在真实世界 ALOHA 机器人任务中的应用

## 相关文件

评估

*   `experiments/robot/aloha/` ：ALOHA 训练和评估文件
    *   `run_aloha_eval.py` 评估脚本（客户端；请参阅下文“服务器端”）
    *   `aloha_utils.py` 评估工具
    *   其他从 [ALOHA 原始 GitHub 仓库](https://github.com/tonyzhaozh/aloha)复制的 ALOHA 机器人环境文件：
        *   `constants.py`
        *   `real_env.py`
        *   `robot_utils.py`
*   `experiments/robot/` ：通用评估工具文件
    *   `openvla_utils.py` 专用评估工具
    *   `robot_utils.py` ：其他评估工具
*   `vla-scripts/deploy.py` ：VLA 服务器部署脚本（服务器端）

注：与 LIBERO 评估设置不同，我们在此使用服务器-客户端接口。如果控制机器人的用户机器没有足够规格的本地 GPU 来运行精细调整后的 VLA 策略，则此方法尤其有用。

训练

*   `experiments/robot/aloha/` ：ALOHA 训练和评估文件
    *   `preprocess_split_aloha_data.py` : ALOHA 数据预处理脚本
*   `vla-scripts/finetune.py` ：VLA 微调脚本

## 设置

设置 conda 环境以训练策略并将其部署到 VLA 服务器上（请参阅 [SETUP.md](SETUP.md) 中的说明）。

## 对 ALOHA 机器人数据进行微调

我们假设您已经收集了一系列关于 ALOHA 机器人的专家演示视频。

首先，使用我们的 `preprocess_split_aloha_data.py` 脚本预处理原始 ALOHA 数据集：将图像尺寸从 480x640 缩小到 256x256，并将其拆分为训练集和验证集。以下是我们论文中“ `put X into pot` 任务的示例（该任务有 3 个可能的目标对象，每个回合 1 个）：

```bash
python experiments/robot/aloha/preprocess_split_aloha_data.py \
  --dataset_path /scr/moojink/data/aloha1_raw/put_green_pepper_into_pot/ \
  --out_base_dir /scr/moojink/data/aloha1_preprocessed/ \
  --percent_val 0.05
python experiments/robot/aloha/preprocess_split_aloha_data.py \
  --dataset_path /scr/moojink/data/aloha1_raw/put_red_pepper_into_pot/ \
  --out_base_dir /scr/moojink/data/aloha1_preprocessed/ \
  --percent_val 0.05
python experiments/robot/aloha/preprocess_split_aloha_data.py \
  --dataset_path /scr/moojink/data/aloha1_raw/put_yellow_corn_into_pot/ \
  --out_base_dir /scr/moojink/data/aloha1_preprocessed/ \
  --percent_val 0.05
```

然后，将预处理后的 ALOHA 数据集转换为与 OpenVLA 微调兼容的单个 RLDS 数据集。此过程与原始 OpenVLA 代码库中的过程相同。有关转换为 RLDS 的说明，请参见[此处](https://github.com/moojink/rlds_dataset_builder) （ [此处](https://github.com/moojink/rlds_dataset_builder/blob/main/aloha1_put_X_into_pot_300_demos/aloha1_put_X_into_pot_300_demos_dataset_builder.py)提供了一个 ALOHA 预处理到 RLDS 的转换脚本示例；该脚本将上述三个预处理数据集转换为一个统一的 RLDS 数据集，并划分训练集和验证集）。

转换为 RLDS 格式后，将数据集（例如，对于上述示例任务，数据集名称为 `aloha1_put_X_into_pot_300_demos` ）注册到我们的数据加载器中，方法是在 `configs.py` （ [此处](prismatic/vla/datasets/rlds/oxe/configs.py#L680) ）、 `transforms.py` （ [此处](prismatic/vla/datasets/rlds/oxe/transforms.py#L928) ）和 `mixtures.py` （ [此处](prismatic/vla/datasets/rlds/oxe/mixtures.py#L216) ）中添加相应的条目。作为参考，这些文件中都包含了我们在论文中使用的 ALOHA 数据集的示例条目。

在进行微调之前，请在 [`prismatic/vla/constants.py`](prismatic/vla/constants.py) 中设置所需的 ALOHA 动作块大小（参见 `ALOHA_CONSTANTS` 中的 `NUM_ACTIONS_CHUNK` ）。我们默认将其设置为 25，因为我们在 ALOHA 设置中使用了 25 Hz 的控制频率，以降低存储成本和训练时间（同时保持机器人运动的平滑性）。如果您使用 50 Hz，我们建议将 `NUM_ACTIONS_CHUNK` 设置为 `50` 通常，1 秒长的动作块是一个不错的默认值。请勿修改 `ACTION_PROPRIO_NORMALIZATION_TYPE` ：由于 ALOHA 机器人动作空间是绝对关节角度，我们不希望使用会裁剪异常值的归一化方案（例如我们用于 LIBERO 相对末端执行器位姿动作的 Q1-Q99 归一化），因为这会阻止模型输出对解决任务至关重要的某些机器人关节角度。

现在开始微调！以下是一个示例命令，用于使用我们的 OFT+ 方案对上述 `put X into pot` 任务中的 OpenVLA 进行微调（“OFT+”中的“+”表示包含 FiLM 以增强语言基础）。请将第一行中的 `X` 替换为您可用的 GPU 数量。

```bash
torchrun --standalone --nnodes 1 --nproc-per-node X vla-scripts/finetune.py \
  --vla_path openvla/openvla-7b \
  --data_root_dir /PATH/TO/RLDS/DATASETS/DIR/ \
  --dataset_name aloha1_put_X_into_pot_300_demos \
  --run_root_dir /YOUR/CHECKPOINTS/AND/LOG/DIR/ \
  --use_l1_regression True \
  --use_diffusion False \
  --use_film True \
  --num_images_in_input 3 \
  --use_proprio True \
  --batch_size 4 \
  --learning_rate 5e-4 \
  --num_steps_before_decay 50000 \
  --max_steps 100005 \
  --use_val_set True \
  --val_freq 10000 \
  --save_freq 10000 \
  --save_latest_checkpoint_only False \
  --image_aug True \
  --lora_rank 32 \
  --wandb_entity "YOUR_WANDB_ENTITY" \
  --wandb_project "YOUR_WANDB_PROJECT" \
  --run_id_note parallel_dec--25_acts_chunk--continuous_acts--L1_regression--3rd_person_img--left_right_wrist_imgs--proprio_state--film
```

如果 `X = 8` 且已评估 10 万步检查点，则上述训练命令应能复现我们在“ `put X into pot` 任务上对 OpenVLA-OFT+ 的训练结果。它将使用 3 张输入图像（1 张第三人称视角图像 + 2 张腕部摄像头图像）对 OpenVLA 进行微调。请注意，我们在达到一定步数后（上述命令中的 5 万步）使用了学习率衰减，因为这样做可以加快训练收敛速度（根据我们的经验，训练 L1 损失会迅速下降）。

最佳微调实践：

*   一般来说，我们建议进行微调，直到训练 L1 损失低于 0.01 并开始趋于平稳。
    *   实现这一目标的一种方法是使用默认学习率 `5e-4` 进行微调，直到损失开始非常缓慢地下降，然后将学习率降低 10 倍至 `5e-5` （这应该会使损失急剧下降），并进行训练，直到训练 L1 损失最终趋于稳定。
*   根据数据集的大小，您可能需要调整一些超参数。例如，如果您使用包含 300 多个示例的大型数据集，则可能需要延迟衰减学习率并延长训练时间以获得最佳性能。过早衰减学习率可能会导致策略并非最优。
*   如果你的任务不需要良好的语言基础（例如，如果只有一个语言指令），则无需使用 FiLM；考虑设置 `--use_film False` 以训练更少的模型参数。
*   请务必使用与训练策略相同的设备/GPU 进行测试！否则，性能可能会大幅下降。如果您将 LoRA 权重合并到用于测试的下游设备上的基础模型中（例如，如果您在 H100 上训练，然后在 A100 上合并权重，最后在 A100 上进行测试），则可以避免性能下降。您可以参考我们的脚本 [vla-scripts/merge\_lora\_weights\_and\_save.py](vla-scripts/merge_lora_weights_and_save.py) ，该脚本用于离线将 LoRA 适配器合并到基础模型中。如果您在微调期间已经将 LoRA 权重合并到 OpenVLA 基础模型中，也没关系；只要您仍然拥有 LoRA 适配器，就可以随时重新下载基础模型并再次合并（ `merge_lora_weights_and_save.py` 将为您处理此操作）。

如果遇到任何问题，请在 GitHub 上创建一个新的 issue。

## 启动 ALOHA 机器人评估

在您将用于启动 VLA 服务器的主 conda 环境 ( `openvla-oft` ) 中，安装一些用于服务器-客户端接口的软件包：

```bash
conda activate openvla-oft
pip install uvicorn fastapi json-numpy
```

在您将用于控制机器人的机器上，设置第二个 conda 环境，该环境将用于运行机器人环境、查询 VLA 服务器以及在环境中执行操作：

```bash
# Create and activate client conda environment
conda create -n openvla-oft-aloha python=3.10 -y
conda activate openvla-oft-aloha

# Install PyTorch
# Use a command specific to your machine: https://pytorch.org/get-started/locally/
pip3 install torch torchvision torchaudio

# Clone openvla-oft repo and pip install to download dependencies
git clone https://github.com/moojink/openvla-oft.git
cd openvla-oft
pip install -e .

# Install packages needed for the ALOHA robot environment
pip install -r experiments/robot/aloha/requirements_aloha.txt
```

在配备用于运行模型推理的 GPU 的机器上启动 VLA 服务器（使用 `openvla-oft` conda 环境）。以下是一个示例命令（可根据需要进行更改）：

```bash
python vla-scripts/deploy.py \
  --pretrained_checkpoint /PATH/TO/FINETUNED/MODEL/CHECKPOINT/DIR/ \
  --use_l1_regression True \
  --use_film True \
  --num_images_in_input 3 \
  --use_proprio True \
  --center_crop True \
  --unnorm_key aloha1_put_X_into_pot_300_demos
```

然后，运行 ALOHA 评估脚本。在 `vla_server_url` 参数中指定 VLA 服务器 URL 或 IP 地址。以下是一个示例命令：

```bash
python experiments/robot/aloha/run_aloha_eval.py \
  --center_crop True \
  --num_open_loop_steps 25 \
  --use_vla_server True \
  --vla_server_url <URL OF VLA SERVER> \
  --num_rollouts_planned <NUM TEST ROLLOUTS> \
  --max_steps <MAX NUM STEPS PER ROLLOUT>
```

如果遇到任何问题，请在 GitHub 上创建一个新的 issue。

## 故障排除技巧

*   提示 1：如果您遇到类似 `ImportError: /lib/x86_64-linux-gnu/libp11-kit.so.0: undefined symbol: ffi_type_pointer, version LIBFFI_BASE_7.0` 的 ROS 错误，请尝试在客户端 conda 环境（ `openvla-oft-aloha` ）中运行以下命令：
    
    ```
    conda install -c conda-forge libffi
    ```