#include "torch_nn/ppo_learner.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace torch_nn {

PPOLearner::PPOLearner(Actor actorIn, Critic criticIn, const PPOConfig& cfg,
                       torch::Device dev)
    : actor(std::move(actorIn)),
      critic(std::move(criticIn)),
      config(cfg),
      device(dev) {
    actor->to(device);
    critic->to(device);
    actorOpt = std::make_unique<torch::optim::Adam>(
        actor->parameters(), torch::optim::AdamOptions(cfg.lr));
    criticOpt = std::make_unique<torch::optim::Adam>(
        critic->parameters(), torch::optim::AdamOptions(cfg.lr));
}

void PPOLearner::setLr(float lr) {
    config.lr = lr;
    for (auto& g : actorOpt->param_groups()) {
        static_cast<torch::optim::AdamOptions&>(g.options()).lr(lr);
    }
    for (auto& g : criticOpt->param_groups()) {
        static_cast<torch::optim::AdamOptions&>(g.options()).lr(lr);
    }
}

void PPOLearner::setEntCoef(float entCoef) {
    config.entCoef = entCoef;
}

PPOStats PPOLearner::update(BatchTensors& batch) {
    PPOStats stats;
    const int64_t N = batch.actions.size(0);
    if (N == 0) return stats;

    actor->train();
    critic->train();

    const int64_t mb = std::max<int64_t>(1, std::min<int64_t>(config.minibatch, N));
    double sumPg = 0.0, sumV = 0.0, sumEnt = 0.0, sumKl = 0.0, sumClip = 0.0;
    int totalSteps = 0;

    for (int ep = 0; ep < config.epochs; ++ep) {
        auto perm = torch::randperm(N, torch::TensorOptions().dtype(torch::kInt64).device(device));
        double epKlSum = 0.0;
        int epSteps = 0;
        bool earlyStop = false;

        for (int64_t start = 0; start < N; start += mb) {
            const int64_t end = std::min<int64_t>(start + mb, N);
            auto idx = perm.slice(0, start, end);

            auto s = batch.states.index_select(0, idx);
            auto m = batch.legalMasks.index_select(0, idx);
            auto a = batch.actions.index_select(0, idx);
            auto oldLp = batch.oldLogp.index_select(0, idx);
            auto adv = batch.adv.index_select(0, idx);
            auto ret = batch.ret.index_select(0, idx);

            auto logits = actor->forward(s, m);
            auto logProbs = torch::log_softmax(logits, -1);
            auto probs = torch::softmax(logits, -1);
            auto curLp = logProbs.gather(1, a.unsqueeze(1)).squeeze(1);

            auto logRatio = (curLp - oldLp).clamp(-20.0f, 20.0f);
            auto ratio = torch::exp(logRatio);

            auto surr1 = ratio * adv;
            auto surr2 = torch::clamp(ratio, 1.0f - config.clip, 1.0f + config.clip) * adv;
            auto pgLoss = -torch::min(surr1, surr2).mean();

            // Entropy over legal actions only (0 * -inf avoided via clamping)
            auto ent = -(probs * logProbs.clamp_min(-1e6f)).sum(-1).mean();
            auto actorLoss = pgLoss - config.entCoef * ent;

            actorOpt->zero_grad();
            actorLoss.backward();
            torch::nn::utils::clip_grad_norm_(actor->parameters(), config.maxGradNorm);
            actorOpt->step();

            auto vPred = critic->forward(s).squeeze(-1);
            auto vLoss = 0.5f * config.vfCoef * torch::mse_loss(vPred, ret);

            criticOpt->zero_grad();
            vLoss.backward();
            torch::nn::utils::clip_grad_norm_(critic->parameters(), config.criticMaxGradNorm);
            criticOpt->step();

            torch::NoGradGuard ng;
            auto approxKl = ((ratio - 1.0f) - logRatio).mean().item<double>();
            auto clipFrac = (torch::abs(ratio - 1.0f).gt(config.clip)).to(torch::kFloat32).mean().item<double>();

            sumPg += pgLoss.item<double>();
            sumV += vLoss.item<double>();
            sumEnt += ent.item<double>();
            sumKl += approxKl;
            sumClip += clipFrac;
            epKlSum += approxKl;
            ++epSteps;
            ++totalSteps;

            if (config.targetKL > 0.0f && approxKl > 2.5 * config.targetKL) {
                earlyStop = true;
                break;
            }
        }

        stats.epochsCompleted = ep + 1;
        if (earlyStop || (config.targetKL > 0.0f && epSteps > 0 &&
                          (epKlSum / epSteps) > 1.5 * config.targetKL)) {
            break;
        }
    }

    if (totalSteps > 0) {
        stats.pgLoss = sumPg / totalSteps;
        stats.vLoss = sumV / totalSteps;
        stats.entropy = sumEnt / totalSteps;
        stats.kl = sumKl / totalSteps;
        stats.clipFraction = sumClip / totalSteps;
    }
    return stats;
}

DistillStats PPOLearner::distillMcts(const algo::ReplayBuffer& buffer, std::mt19937_64& rng,
                                     int batchSize, int steps, float weight) {
    DistillStats stats;
    if (buffer.empty() || steps <= 0 || batchSize <= 0) return stats;

    actor->train();
    critic->train();

    std::vector<go::Sample> batch;
    for (int st = 0; st < steps; ++st) {
        buffer.sample(batchSize, rng, batch);
        const int64_t B = static_cast<int64_t>(batch.size());
        if (B == 0) break;

        auto statesCpu = torch::empty(
            {B, go::kInputPlanes, go::kBoardSize, go::kBoardSize},
            torch::kFloat32);
        auto masksCpu = torch::zeros({B, go::kPolicySize}, torch::kFloat32);
        auto polCpu = torch::empty({B, go::kPolicySize}, torch::kFloat32);
        auto valCpu = torch::empty({B}, torch::kFloat32);

        float* sPtr = statesCpu.data_ptr<float>();
        float* mPtr = masksCpu.data_ptr<float>();
        float* pPtr = polCpu.data_ptr<float>();
        float* vPtr = valCpu.data_ptr<float>();

        constexpr int kObsElems = go::kInputPlanes * go::kCells;
        for (int64_t i = 0; i < B; ++i) {
            std::copy(batch[i].obs.begin(), batch[i].obs.end(), sPtr + i * kObsElems);
            for (int a : batch[i].legalCanonicalActions) {
                mPtr[i * go::kPolicySize + a] = 1.0f;
            }
            std::copy(batch[i].policy.begin(), batch[i].policy.end(),
                      pPtr + i * go::kPolicySize);
            vPtr[i] = batch[i].value;
        }

        auto states = statesCpu.to(device);
        auto masks = masksCpu.to(device);
        auto targetPol = polCpu.to(device);
        auto targetVal = valCpu.to(device);

        auto logits = actor->forward(states, masks);
        auto logProbs = torch::log_softmax(logits, -1);
        auto polLoss = -(targetPol * logProbs.clamp_min(-1e6f)).sum(-1).mean();

        actorOpt->zero_grad();
        (weight * polLoss).backward();
        torch::nn::utils::clip_grad_norm_(actor->parameters(), config.maxGradNorm);
        actorOpt->step();

        auto vPred = critic->forward(states).squeeze(-1);
        auto vLoss = torch::mse_loss(vPred, targetVal);

        criticOpt->zero_grad();
        (weight * vLoss).backward();
        torch::nn::utils::clip_grad_norm_(critic->parameters(), config.criticMaxGradNorm);
        criticOpt->step();

        stats.policyLoss += polLoss.item<double>();
        stats.valueLoss += vLoss.item<double>();
        ++stats.steps;
    }

    if (stats.steps > 0) {
        stats.policyLoss /= stats.steps;
        stats.valueLoss /= stats.steps;
    }
    return stats;
}

void PPOLearner::saveOptimizer(const std::string& path) const {
    saveOptimizer(path + ".actor", path + ".critic");
}

void PPOLearner::loadOptimizer(const std::string& path) {
    loadOptimizer(path + ".actor", path + ".critic");
}

void PPOLearner::saveOptimizer(const std::string& actorOptPath,
                               const std::string& criticOptPath) const {
    {
        torch::serialize::OutputArchive ar;
        actorOpt->save(ar);
        ar.save_to(actorOptPath);
    }
    {
        torch::serialize::OutputArchive ar;
        criticOpt->save(ar);
        ar.save_to(criticOptPath);
    }
}

void PPOLearner::loadOptimizer(const std::string& actorOptPath,
                               const std::string& criticOptPath) {
    {
        torch::serialize::InputArchive ar;
        ar.load_from(actorOptPath);
        actorOpt->load(ar);
    }
    {
        torch::serialize::InputArchive ar;
        ar.load_from(criticOptPath);
        criticOpt->load(ar);
    }
}

}  // namespace torch_nn
