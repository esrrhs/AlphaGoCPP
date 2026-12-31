# AlphaGoCPP

[![CI](https://github.com/esrrhs/AlphaGoCPP/actions/workflows/ci.yml/badge.svg)](https://github.com/esrrhs/AlphaGoCPP/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](CMakeLists.txt)
[![LibTorch](https://img.shields.io/badge/LibTorch-PyTorch%20C%2B%2B-EE4C2C.svg)](https://pytorch.org/cppdocs/)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)](.github/workflows/ci.yml)

Pure C++20 + LibTorch implementation of a standard 19×19 Go (Weiqi, Chinese rules) reinforcement learning AI, trained with On-policy PPO Actor-Critic (GroupNorm + GlobalPool residual CNN), historical league opponent pool, and potential-based reward shaping (PBRS).

[中文 README](README_zh.md)

## Features

- **19×19 Go Rules** (`src/go/board.*`):
  - Black moves first; full liberty counting, group capture, no-suicide, and simple ko rule.
  - Terminates on two consecutive passes or max plies (`400`), scored by Chinese / Tromp-Taylor area scoring (`komi = 7.5`), with `undo()` support.
  - Action space: `362` (`361` board intersections + `1` Pass).
- **State Features & Rule Agent** (`src/go/features.*`, `src/go/agents.*`):
  - 6 `19×19` planes: own stones, opponent stones, ko point, last move, opponent pass flag, and side-to-move color indicator.
  - Tactical `greedy` rule opponent and Tromp-Taylor PBRS potential evaluation.
- **PPO Actor-Critic** (`src/torch_nn/ppo_models.*`, `src/torch_nn/ppo_learner.*`):
  - Independent **Actor** and **Critic** with GroupNorm + GlobalPool residual blocks; zero-initialized final layers.
  - Policy head combines `1×1` spatial conv logits (`361`) with a global-pooled pass logit (`1`) -> `362` logits, masked by legal actions (`-1e9`).
  - Clipped surrogate objective + entropy regularization, KL early stopping, gradient clipping, and optional MCTS distillation.
- **Rollout League & Evaluation** (`src/algo/rollout.*`, `src/algo/eval_actor.*`, `src/algo/mcts.*`):
  - Synchronous batched self-play against current policy, frozen historical snapshots (recent + geometric archive), `greedy` rule agent, or optional PUCT MCTS search opponent.
  - Periodic evaluation against `greedy` written to `eval_vs_greedy.csv`, plus per-update `train_metrics.csv`.

## Build

```bash
export CMAKE_PREFIX_PATH=$(python3 -c "import torch; print(torch.utils.cmake_prefix_path)")
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 2
ctest --test-dir build --output-on-failure
```

Make sure LibTorch shared libraries are on the dynamic linker path:

```bash
export LD_LIBRARY_PATH=$(python3 -c "import os,torch;print(os.path.join(os.path.dirname(torch.__file__),'lib'))"):$LD_LIBRARY_PATH   # Linux
export DYLD_LIBRARY_PATH=$(python3 -c "import os,torch;print(os.path.join(os.path.dirname(torch.__file__),'lib'))"):$DYLD_LIBRARY_PATH # macOS
```

## Training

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

On CUDA machines, pass `--backend cuda` and scale up `--channels 64 --blocks 6 --games 256`. To resume from a checkpoint, add `--resume ckpt_ppo32`.

## Evaluation

```bash
# Against greedy rule agent
./build/alphago_eval --ckpt ckpt_ppo32 --games 50 --opponent greedy

# Against another checkpoint
./build/alphago_eval --ckpt ckpt_ppo32 --games 50 --opponent ckpt --opp-ckpt other_ckpt
```

## License

MIT License — see [LICENSE](LICENSE).
