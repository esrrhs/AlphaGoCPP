#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "go/board.h"

namespace go {

constexpr int kNumSymmetries = 1;
constexpr int kInputPlanes = 6;
constexpr int kPolicySize = kActionSpace;  // 362 (361 board + 1 pass)

using PolicyArray = std::array<float, kPolicySize>;

// Encode the 19x19 Go board from the side-to-move's perspective:
// Layout: [6][19][19], flattened (2166 floats):
//   plane 0: own stones
//   plane 1: opponent stones
//   plane 2: ko-forbidden point (one-hot)
//   plane 3: last move point (one-hot)
//   plane 4: opponent just passed (1.0 everywhere if consecutivePasses == 1)
//   plane 5: color indicator (1.0 if Black to move, 0.0 if White to move)
void encodeBoard(const Board& b, float* out);

void encodeLegalMask(const Board& b, float* maskOut);

struct Sample {
    std::array<float, kInputPlanes * kCells> obs{};
    std::vector<int> legalCanonicalActions;
    PolicyArray policy{};
    float value = 0.0f;
};

Sample makeSample(const Board& b, const PolicyArray& canonicalPolicy, float value);

}  // namespace go
