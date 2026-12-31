#include "go/features.h"

#include <cstring>

namespace go {

void encodeBoard(const Board& b, float* out) {
    constexpr int kPlaneSize = kCells;
    std::memset(out, 0, sizeof(float) * kInputPlanes * kPlaneSize);

    const Cell me = sideCell(b.toMove());
    const Cell opp = opponentCell(me);

    float* pOwn = out + 0 * kPlaneSize;
    float* pOpp = out + 1 * kPlaneSize;
    float* pKo = out + 2 * kPlaneSize;
    float* pLast = out + 3 * kPlaneSize;
    float* pPass = out + 4 * kPlaneSize;
    float* pColor = out + 5 * kPlaneSize;

    for (int pos = 0; pos < kCells; ++pos) {
        if (b.at(pos) == me) pOwn[pos] = 1.0f;
        else if (b.at(pos) == opp) pOpp[pos] = 1.0f;
    }
    if (b.koSq() >= 0 && b.koSq() < kCells) pKo[b.koSq()] = 1.0f;
    if (b.lastAction() >= 0 && b.lastAction() < kCells) pLast[b.lastAction()] = 1.0f;
    if (b.consecutivePasses() > 0) {
        for (int i = 0; i < kPlaneSize; ++i) pPass[i] = 1.0f;
    }
    if (b.toMove() == Side::Black) {
        for (int i = 0; i < kPlaneSize; ++i) pColor[i] = 1.0f;
    }
}

void encodeLegalMask(const Board& b, float* maskOut) {
    std::memset(maskOut, 0, sizeof(float) * kPolicySize);
    for (int a : b.legalMovesRef()) {
        maskOut[a] = 1.0f;
    }
}

Sample makeSample(const Board& b, const PolicyArray& canonicalPolicy, float value) {
    Sample s;
    encodeBoard(b, s.obs.data());
    s.legalCanonicalActions = b.legalMovesRef();
    s.policy = canonicalPolicy;
    s.value = value;
    return s;
}

}  // namespace go
