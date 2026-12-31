#include "torch_nn/ppo_models.h"

namespace torch_nn {

namespace {

int64_t chooseNumGroups(int64_t channels) {
    for (int64_t g : {8, 4, 2, 1}) {
        if (channels % g == 0) return g;
    }
    return 1;
}

}  // namespace

PpoResBlockImpl::PpoResBlockImpl(int64_t channels) {
    const int64_t groups = chooseNumGroups(channels);
    conv1 = register_module("conv1", torch::nn::Conv2d(
        torch::nn::Conv2dOptions(channels, channels, 3).padding(1).bias(false)));
    gn1 = register_module("gn1", torch::nn::GroupNorm(groups, channels));
    conv2 = register_module("conv2", torch::nn::Conv2d(
        torch::nn::Conv2dOptions(channels, channels, 3).padding(1).bias(false)));
    gn2 = register_module("gn2", torch::nn::GroupNorm(groups, channels));
    gpoolFc = register_module("gpoolFc", torch::nn::Linear(channels * 2, channels));
}

torch::Tensor PpoResBlockImpl::forward(torch::Tensor x) {
    auto h = torch::relu(gn1(conv1(x)));
    auto g = torch::cat({h.mean({2, 3}), h.amax({2, 3})}, 1);
    auto gb = gpoolFc(g).unsqueeze(-1).unsqueeze(-1);
    auto out = gn2(conv2(h + gb));
    return torch::relu(out + x);
}

ActorImpl::ActorImpl(const ModelConfig& cfg) : config(cfg) {
    const int64_t c = cfg.channels;
    const int64_t groups = chooseNumGroups(c);

    convIn = register_module("convIn", torch::nn::Conv2d(
        torch::nn::Conv2dOptions(go::kInputPlanes, c, 3).padding(1).bias(false)));
    gnIn = register_module("gnIn", torch::nn::GroupNorm(groups, c));

    blocks.reserve(cfg.blocks);
    for (int64_t i = 0; i < cfg.blocks; ++i) {
        blocks.push_back(register_module("block_" + std::to_string(i), PpoResBlock(c)));
    }

    policyConv1 = register_module("policyConv1", torch::nn::Conv2d(
        torch::nn::Conv2dOptions(c, c, 3).padding(1).bias(false)));
    policyGn = register_module("policyGn", torch::nn::GroupNorm(groups, c));
    policyGpoolFc = register_module("policyGpoolFc", torch::nn::Linear(c * 2, c));
    policyConv2 = register_module("policyConv2", torch::nn::Conv2d(
        torch::nn::Conv2dOptions(c, 1, 1).bias(true)));
    passFc = register_module("passFc", torch::nn::Linear(c * 2, 1));

    torch::NoGradGuard ng;
    policyConv2->weight.zero_();
    if (policyConv2->bias.defined()) policyConv2->bias.zero_();
    passFc->weight.zero_();
    if (passFc->bias.defined()) passFc->bias.zero_();
}

torch::Tensor ActorImpl::forward(torch::Tensor states, torch::Tensor legalMask) {
    auto h = torch::relu(gnIn(convIn(states)));
    for (auto& blk : blocks) h = blk->forward(h);

    auto p = torch::relu(policyGn(policyConv1(h)));
    auto g = torch::cat({p.mean({2, 3}), p.amax({2, 3})}, 1);
    p = p + policyGpoolFc(g).unsqueeze(-1).unsqueeze(-1);

    const int64_t B = p.size(0);
    auto boardLogits = policyConv2(p).reshape({B, go::kCells});
    auto passLogit = passFc(g);  // [B, 1]
    auto logits = torch::cat({boardLogits, passLogit}, 1);  // [B, 362]

    auto illegal = legalMask.le(0.5f);
    return logits.masked_fill(illegal, -1e9f);
}

void ActorImpl::save(const std::string& path) const {
    torch::serialize::OutputArchive archive;
    torch::nn::Module::save(archive);
    archive.save_to(path);
}

void ActorImpl::load(const std::string& path) {
    torch::serialize::InputArchive archive;
    archive.load_from(path);
    torch::nn::Module::load(archive);
}

CriticImpl::CriticImpl(const ModelConfig& cfg) : config(cfg) {
    const int64_t c = cfg.channels;
    const int64_t groups = chooseNumGroups(c);

    convIn = register_module("convIn", torch::nn::Conv2d(
        torch::nn::Conv2dOptions(go::kInputPlanes, c, 3).padding(1).bias(false)));
    gnIn = register_module("gnIn", torch::nn::GroupNorm(groups, c));

    blocks.reserve(cfg.blocks);
    for (int64_t i = 0; i < cfg.blocks; ++i) {
        blocks.push_back(register_module("block_" + std::to_string(i), PpoResBlock(c)));
    }

    const int64_t vc = 16;
    valueConv = register_module("valueConv", torch::nn::Conv2d(
        torch::nn::Conv2dOptions(c, vc, 1).bias(false)));
    valueGn = register_module("valueGn", torch::nn::GroupNorm(chooseNumGroups(vc), vc));
    valueFc1 = register_module("valueFc1", torch::nn::Linear(vc * 2, cfg.valueHidden));
    valueFc2 = register_module("valueFc2", torch::nn::Linear(cfg.valueHidden, 1));

    torch::NoGradGuard ng;
    valueFc2->weight.zero_();
    if (valueFc2->bias.defined()) valueFc2->bias.zero_();
}

torch::Tensor CriticImpl::forward(torch::Tensor states) {
    auto h = torch::relu(gnIn(convIn(states)));
    for (auto& blk : blocks) h = blk->forward(h);
    auto v = torch::relu(valueGn(valueConv(h)));
    auto g = torch::cat({v.mean({2, 3}), v.amax({2, 3})}, 1);
    v = torch::relu(valueFc1(g));
    return valueFc2(v);
}

void CriticImpl::save(const std::string& path) const {
    torch::serialize::OutputArchive archive;
    torch::nn::Module::save(archive);
    archive.save_to(path);
}

void CriticImpl::load(const std::string& path) {
    torch::serialize::InputArchive archive;
    archive.load_from(path);
    torch::nn::Module::load(archive);
}

void copyActorParameters(Actor& src, Actor& dst) {
    torch::NoGradGuard ng;
    auto sp = src->parameters();
    auto dp = dst->parameters();
    for (size_t i = 0; i < sp.size(); ++i) dp[i].copy_(sp[i]);
    auto sb = src->buffers();
    auto db = dst->buffers();
    for (size_t i = 0; i < sb.size(); ++i) db[i].copy_(sb[i]);
}

void copyCriticParameters(Critic& src, Critic& dst) {
    torch::NoGradGuard ng;
    auto sp = src->parameters();
    auto dp = dst->parameters();
    for (size_t i = 0; i < sp.size(); ++i) dp[i].copy_(sp[i]);
    auto sb = src->buffers();
    auto db = dst->buffers();
    for (size_t i = 0; i < sb.size(); ++i) db[i].copy_(sb[i]);
}

}  // namespace torch_nn
