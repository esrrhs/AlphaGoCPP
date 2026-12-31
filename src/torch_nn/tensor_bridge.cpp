#include "torch_nn/tensor_bridge.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "algo/ppo.h"

namespace torch_nn {

BatchTensors transitionsToBatch(const std::vector<algo::Transition>& trInput,
                                float gamma, float lambda,
                                torch::Device device) {
    BatchTensors batch;
    const int64_t N = static_cast<int64_t>(trInput.size());
    if (N == 0) return batch;

    std::vector<algo::Transition> tr = trInput;
    algo::assignEpisodeReturns(tr, gamma, lambda);

    auto statesCpu = torch::empty(
        {N, go::kInputPlanes, go::kBoardSize, go::kBoardSize},
        torch::kFloat32);
    auto masksCpu = torch::zeros({N, go::kPolicySize}, torch::kFloat32);
    auto actionsCpu = torch::empty({N}, torch::kInt64);
    auto oldLogpCpu = torch::empty({N}, torch::kFloat32);
    auto advCpu = torch::empty({N}, torch::kFloat32);
    auto retCpu = torch::empty({N}, torch::kFloat32);
    auto oldValCpu = torch::empty({N}, torch::kFloat32);

    float* sPtr = statesCpu.data_ptr<float>();
    float* mPtr = masksCpu.data_ptr<float>();
    int64_t* aPtr = actionsCpu.data_ptr<int64_t>();
    float* lpPtr = oldLogpCpu.data_ptr<float>();
    float* advPtr = advCpu.data_ptr<float>();
    float* retPtr = retCpu.data_ptr<float>();
    float* vPtr = oldValCpu.data_ptr<float>();

    double advSum = 0.0;
    for (int64_t i = 0; i < N; ++i) {
        std::copy(tr[i].obs.begin(), tr[i].obs.end(), sPtr + i * algo::kObsSize);
        for (int a : tr[i].legalActions) {
            mPtr[i * go::kPolicySize + a] = 1.0f;
        }
        aPtr[i] = tr[i].action;
        lpPtr[i] = tr[i].logp;
        advPtr[i] = tr[i].adv;
        retPtr[i] = tr[i].ret;
        vPtr[i] = tr[i].value;
        advSum += tr[i].adv;
    }

    const double mean = advSum / static_cast<double>(N);
    double varSum = 0.0;
    for (int64_t i = 0; i < N; ++i) {
        const double d = advPtr[i] - mean;
        varSum += d * d;
    }
    const double stdDev = std::sqrt(varSum / static_cast<double>(N) + 1e-8);
    for (int64_t i = 0; i < N; ++i) {
        advPtr[i] = static_cast<float>((advPtr[i] - mean) / stdDev);
    }

    batch.states = statesCpu.to(device);
    batch.legalMasks = masksCpu.to(device);
    batch.actions = actionsCpu.to(device);
    batch.oldLogp = oldLogpCpu.to(device);
    batch.adv = advCpu.to(device);
    batch.ret = retCpu.to(device);
    batch.oldValue = oldValCpu.to(device);
    return batch;
}

}  // namespace torch_nn
