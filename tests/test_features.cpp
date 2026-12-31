#include <gtest/gtest.h>

#include <array>

#include "go/board.h"
#include "go/features.h"

using namespace go;

TEST(GoFeaturesTest, EncodeInitialBoardAndMask) {
    Board b;
    std::array<float, kInputPlanes * kCells> obs{};
    encodeBoard(b, obs.data());

    // Plane 5 (color indicator) = 1.0 everywhere for Black to move
    float sumColor = 0.0f;
    for (int i = 0; i < kCells; ++i) sumColor += obs[5 * kCells + i];
    EXPECT_FLOAT_EQ(sumColor, static_cast<float>(kCells));

    std::array<float, kPolicySize> mask{};
    encodeLegalMask(b, mask.data());
    float maskSum = 0.0f;
    for (float v : mask) maskSum += v;
    EXPECT_FLOAT_EQ(maskSum, 362.0f);
}
