#include "algo/replay.h"

#include <algorithm>

namespace algo {

ReplayBuffer::ReplayBuffer(size_t capacity) : capacity_(std::max<size_t>(1, capacity)) {
    buf_.reserve(std::min<size_t>(capacity_, 4096));
}

void ReplayBuffer::push(const go::Sample& s) {
    if (buf_.size() < capacity_) {
        buf_.push_back(s);
    } else {
        buf_[head_] = s;
        head_ = (head_ + 1) % capacity_;
    }
}

void ReplayBuffer::pushBatch(const std::vector<go::Sample>& samples) {
    for (const auto& s : samples) push(s);
}

void ReplayBuffer::sample(int count, std::mt19937_64& rng,
                          std::vector<go::Sample>& out) const {
    out.clear();
    if (buf_.empty() || count <= 0) return;
    out.reserve(static_cast<size_t>(count));
    std::uniform_int_distribution<size_t> dist(0, buf_.size() - 1);
    for (int i = 0; i < count; ++i) {
        out.push_back(buf_[dist(rng)]);
    }
}

}  // namespace algo
