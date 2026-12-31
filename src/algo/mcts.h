#pragma once

#include <array>
#include <cstdint>
#include <random>
#include <vector>

#include "go/board.h"
#include "go/features.h"

namespace algo {

using PolicyArray = go::PolicyArray;

struct MCTSConfig {
    int simulations = 64;
    float cPuct = 1.5f;
    float fpuReduction = 0.2f;
    float dirichletAlpha = 0.3f;
    float dirichletEps = 0.25f;
    bool addNoise = false;
};

class Evaluator {
public:
    virtual ~Evaluator() = default;
    // Evaluates boards; policies are indexed in BOARD action space (or
    // canonical — we use BOARD action space in MCTS for simplicity).
    virtual void evaluate(const std::vector<go::Board>& boards,
                          std::vector<PolicyArray>& policies,
                          std::vector<float>& values) = 0;
};

class MCTS {
public:
    MCTS(Evaluator& eval, const MCTSConfig& cfg);

    // Runs simulations from `rootBoard`, returns canonical visit policy and
    // chosen board-coordinate action.
    int search(const go::Board& rootBoard, float temperature,
               std::mt19937_64& rng, PolicyArray* outCanonicalPolicy = nullptr);

private:
    struct Node {
        int action = -1;  // board action from parent
        int parent = -1;
        int visits = 0;
        float valueSum = 0.0f;
        float prior = 0.0f;
        go::Side sideToMove = go::Side::Black;
        bool expanded = false;
        std::vector<int> children;

        float qValue() const { return visits > 0 ? valueSum / static_cast<float>(visits) : 0.0f; }
    };

    Evaluator& eval_;
    MCTSConfig cfg_;
};

}  // namespace algo
