# AlphaGoCPP

[![CI](https://github.com/esrrhs/AlphaGoCPP/actions/workflows/ci.yml/badge.svg)](https://github.com/esrrhs/AlphaGoCPP/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](CMakeLists.txt)
[![LibTorch](https://img.shields.io/badge/LibTorch-PyTorch%20C%2B%2B-EE4C2C.svg)](https://pytorch.org/cppdocs/)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](.github/workflows/ci.yml)

纯 C++20 + LibTorch 实现的标准 19×19 围棋（中国规则）强化学习 AI，采用 On-policy PPO Actor-Critic（GroupNorm + GlobalPool 残差 CNN）、历史对手池联赛与势能差分奖励（PBRS）进行训练。

[English README](README.md)

## 功能特性

- **19×19 围棋规则**（`src/go/board.*`）：
  - 黑先白后，完整气数计算、提子、禁自杀与简单打劫（Ko）规则。
  - 双方连续停一手或达最大步数（`400`）终局，按中国规则 / Tromp-Taylor 面积数子（贴 7.5 目）判胜负，支持 `undo()`。
  - 动作空间：`362`（`361` 棋盘交叉点 + `1` 停一手）。
- **状态特征与规则对手**（`src/go/features.*`、`src/go/agents.*`）：
  - 6 平面 `19×19` 输入：己方棋子、对方棋子、劫禁着点、上一步落点、对手停一手标志、当前执黑/执白标志。
  - 战术 `greedy` 规则对手与 Tromp-Taylor 面积差 PBRS 势能评估。
- **PPO 模型与训练器**（`src/torch_nn/ppo_models.*`、`src/torch_nn/ppo_learner.*`）：
  - 独立的 **Actor** 与 **Critic**（GroupNorm + GlobalPool 残差主干，末层零初始化）。
  - 策略头由 `1×1` 卷积落点 logits（361）与全局池化 Pass logit（1）拼接为 `362` 维 logits，非法着法掩码为 `-1e9`。
  - 独立 Adam、PPO clipped surrogate + 熵正则、KL 提前停止、梯度裁剪，并保留可选 MCTS 蒸馏接口。
- **Rollout 联赛与评测**（`src/algo/rollout.*`、`src/algo/eval_actor.*`、`src/algo/mcts.*`）：
  - 支持纯自对弈、历史池冻结快照（recent + 几何归档 archive）、`greedy` 规则对手及可选 PUCT MCTS 搜索对手。
  - 每轮记录 `train_metrics.csv`，周期评测对战 `greedy` 写入 `eval_vs_greedy.csv`。

## 构建

```bash
export CMAKE_PREFIX_PATH=$(python3 -c "import torch; print(torch.utils.cmake_prefix_path)")
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 2
ctest --test-dir build --output-on-failure
```

运行前需配置 LibTorch 动态库路径：

```bash
export LD_LIBRARY_PATH=$(python3 -c "import os,torch;print(os.path.join(os.path.dirname(torch.__file__),'lib'))"):$LD_LIBRARY_PATH   # Linux
export DYLD_LIBRARY_PATH=$(python3 -c "import os,torch;print(os.path.join(os.path.dirname(torch.__file__),'lib'))"):$DYLD_LIBRARY_PATH # macOS
```

## 训练

```bash
./build/alphago_train \
    --backend cpu --threads 2 --torch-threads 2 \
    --updates 100000 \
    --channels 32 --blocks 3 --value-hidden 64 \
    --games 64 --epochs 2 --mb 2048 --lr 3e-4 \
    --clip 0.2 --ent 0.02 --gamma 1.0 --lambda 0.95 --target-kl 0.03 \
    --oracle-reward --oracle-coef 0.02 \
    --pool-size 16 --archive-size 16 --pool-every 20 \
    --historical-prob 0.15 --rule-opponent-prob 0.20 --random-open-plies 4 \
    --out ckpt_ppo32 --eval-every 25 --eval-games 20 --snapshot-every 50 --seed 1
```

CUDA 机器上可切换 `--backend cuda` 并增大网络与批量（如 `--channels 64 --blocks 6 --games 256`）。续训只需添加 `--resume ckpt_ppo32`。

## 独立评测

```bash
# 对战 greedy 规则对手
./build/alphago_eval --ckpt ckpt_ppo32 --games 50 --opponent greedy

# 对战另一检查点
./build/alphago_eval --ckpt ckpt_ppo32 --games 50 --opponent ckpt --opp-ckpt other_ckpt
```

## 开源协议

MIT License — 详见 [LICENSE](LICENSE)。
