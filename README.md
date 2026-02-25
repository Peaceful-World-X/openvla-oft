# 优化视觉-语言-动作模型：提升速度和成功率

**项目网站： [https://openvla-oft.github.io/](https://openvla-oft.github.io/)**

**论文链接： [https://arxiv.org/abs/2502.19645](https://arxiv.org/abs/2502.19645)**

**概要视频： [https://youtu.be/T3Zkkr\_NTSA](https://youtu.be/T3Zkkr_NTSA)**

## 系统要求

推理：

*   用于 LIBERO 模拟基准测试任务的 1 个 GPU，配备约 16 GB 显存
*   用于 ALOHA 机器人任务的 1 个 GPU，配备约 18 GB 显存

训练：

*   根据所需的训练设置（默认数据类型为 bfloat16），需要 1 到 8 个 GPU，显存容量为 27 到 80 GB。详情请参阅[我们项目网站上的常见问题解答](https://openvla-oft.github.io/#train-compute) 。

## 快速入门

首先，设置 conda 环境。

```bash
# Create and activate conda environment
conda create -n openvla-oft python=3.10 -y
conda activate openvla-oft

# Install PyTorch
# Use a command specific to your machine: https://pytorch.org/get-started/locally/
pip3 install torch torchvision torchaudio

# Clone openvla-oft repo and pip install to download dependencies
git clone https://github.com/moojink/openvla-oft.git
cd openvla-oft
pip install -e .

# Install Flash Attention 2 for training (https://github.com/Dao-AILab/flash-attention)
#   =>> If you run into difficulty, try `pip cache remove flash_attn` first
pip install packaging ninja
ninja --version; echo $?  # Verify Ninja --> should return exit code "0"
pip install "flash-attn==2.5.5" --no-build-isolation
```

然后，运行以下 Python 脚本以下载预训练的 OpenVLA-OFT 检查点并运行推理以生成动作块：

```python
import pickle
from experiments.robot.libero.run_libero_eval import GenerateConfig
from experiments.robot.openvla_utils import get_action_head, get_processor, get_proprio_projector, get_vla, get_vla_action
from prismatic.vla.constants import NUM_ACTIONS_CHUNK, PROPRIO_DIM

# Instantiate config (see class GenerateConfig in experiments/robot/libero/run_libero_eval.py for definitions)
cfg = GenerateConfig(
    pretrained_checkpoint = "moojink/openvla-7b-oft-finetuned-libero-spatial",
    use_l1_regression = True,
    use_diffusion = False,
    use_film = False,
    num_images_in_input = 2,
    use_proprio = True,
    load_in_8bit = False,
    load_in_4bit = False,
    center_crop = True,
    num_open_loop_steps = NUM_ACTIONS_CHUNK,
    unnorm_key = "libero_spatial_no_noops",
)

# Load OpenVLA-OFT policy and inputs processor
vla = get_vla(cfg)
processor = get_processor(cfg)

# Load MLP action head to generate continuous actions (via L1 regression)
action_head = get_action_head(cfg, llm_dim=vla.llm_dim)

# Load proprio projector to map proprio to language embedding space
proprio_projector = get_proprio_projector(cfg, llm_dim=vla.llm_dim, proprio_dim=PROPRIO_DIM)

# Load sample observation:
#   observation (dict): {
#     "full_image": primary third-person image,
#     "wrist_image": wrist-mounted camera image,
#     "state": robot proprioceptive state,
#     "task_description": task description,
#   }
with open("experiments/robot/libero/sample_libero_spatial_observation.pkl", "rb") as file:
    observation = pickle.load(file)

# Generate robot action chunk (sequence of future actions)
actions = get_vla_action(cfg, vla, processor, observation, observation["task_description"], action_head, proprio_projector)
print("Generated action chunk:")
for act in actions:
    print(act)
```

## 安装

有关设置 conda 环境的说明，请参阅 [SETUP.md](SETUP.md) 。

## 培训与评估

有关 LIBERO 仿真基准任务套件的微调/评估，请参阅 [LIBERO.md](LIBERO.md) 。

请参阅 [ALOHA.md](ALOHA.md) ，了解如何在真实世界的 ALOHA 机器人任务上进行微调/评估。

## 支持

如果您遇到任何问题，请在 GitHub 上创建一个新的 issue。如果您在 2 个工作日内没有收到回复，请发送电子邮件至 Moo Jin Kim（ [moojink@cs.stanford.edu](mailto:moojink@cs.stanford.edu) ）让他注意到该问题。

## 引用

如果您在工作中使用了我们的代码，请引用[我们的论文](https://arxiv.org/abs/2502.19645) ：

```bibtex
@article{kim2025fine,
  title={Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success},
  author={Kim, Moo Jin and Finn, Chelsea and Liang, Percy},
  journal={arXiv preprint arXiv:2502.19645},
  year={2025}
}
```