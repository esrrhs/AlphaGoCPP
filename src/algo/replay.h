#pragma once

#include <cstddef>
#include <random>
#include <vector>

#include "go/features.h"

namespace algo {

class ReplayBuffer {
public:
    explicit ReplayBuffer(size_t capacity = 50000);

    void push(const go::Sample& s);
    void pushBatch(const std::vector<go::Sample>& samples);
    void sample(int count, std::mt19937_64& rng, std::vector<go::Sample>& out) const;

    size_t size() const { return buf_.size(); }
    bool empty() const { return buf_.empty(); }
    void clear() {
        buf_.clear();
        head_ = 0;
    }

private:
    size_t capacity_;
    size_t head_ = 0;
    std::vector<go::Sample> buf_;
};

}  // namespace algo
