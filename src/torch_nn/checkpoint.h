#pragma once

#include <cstdint>
#include <string>

#include "torch_nn/model.h"

namespace torch_nn {

struct CheckpointMeta {
    int64_t update = 0;
    ModelConfig config;
    int sims = 0;
    uint64_t seed = 0;
};

void saveCheckpoint(const GoNet& net, const std::string& dir, int64_t update, int sims,
                    uint64_t seed);

bool readMeta(const std::string& dir, CheckpointMeta& meta);

bool loadCheckpoint(GoNet& net, const std::string& dir);

}  // namespace torch_nn
