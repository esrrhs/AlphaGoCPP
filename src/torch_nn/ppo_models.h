#pragma once

#include <torch/torch.h>

#include <string>
#include <vector>

#include "torch_nn/model.h"

namespace torch_nn {

struct PpoResBlockImpl : torch::nn::Module {
    explicit PpoResBlockImpl(int64_t channels);
    torch::Tensor forward(torch::Tensor x);

    torch::nn::Conv2d conv1{nullptr};
    torch::nn::GroupNorm gn1{nullptr};
    torch::nn::Conv2d conv2{nullptr};
    torch::nn::GroupNorm gn2{nullptr};
    torch::nn::Linear gpoolFc{nullptr};
};
TORCH_MODULE(PpoResBlock);

// Policy network (Actor) for 19x19 Go.
// Input:  states    [B, 6, 19, 19]
//         legalMask [B, 362] (1.0 legal / 0.0 illegal)
// Output: logits    [B, 362] (361 board + 1 pass) with illegal actions masked to -1e9.
class ActorImpl : public torch::nn::Module {
public:
    explicit ActorImpl(const ModelConfig& cfg = ModelConfig{});

    torch::Tensor forward(torch::Tensor states, torch::Tensor legalMask);

    void save(const std::string& path) const;
    void load(const std::string& path);

    ModelConfig config;
    torch::nn::Conv2d convIn{nullptr};
    torch::nn::GroupNorm gnIn{nullptr};
    std::vector<PpoResBlock> blocks;
    torch::nn::Conv2d policyConv1{nullptr};
    torch::nn::GroupNorm policyGn{nullptr};
    torch::nn::Linear policyGpoolFc{nullptr};
    torch::nn::Conv2d policyConv2{nullptr};
    torch::nn::Linear passFc{nullptr};
};
TORCH_MODULE(Actor);

// Value network (Critic) for 19x19 Go.
// Input:  states [B, 6, 19, 19]
// Output: value  [B, 1]
class CriticImpl : public torch::nn::Module {
public:
    explicit CriticImpl(const ModelConfig& cfg = ModelConfig{});

    torch::Tensor forward(torch::Tensor states);

    void save(const std::string& path) const;
    void load(const std::string& path);

    ModelConfig config;
    torch::nn::Conv2d convIn{nullptr};
    torch::nn::GroupNorm gnIn{nullptr};
    std::vector<PpoResBlock> blocks;
    torch::nn::Conv2d valueConv{nullptr};
    torch::nn::GroupNorm valueGn{nullptr};
    torch::nn::Linear valueFc1{nullptr};
    torch::nn::Linear valueFc2{nullptr};
};
TORCH_MODULE(Critic);

void copyActorParameters(Actor& src, Actor& dst);
void copyCriticParameters(Critic& src, Critic& dst);

}  // namespace torch_nn
