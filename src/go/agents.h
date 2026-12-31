#pragma once

#include <random>

#include "go/board.h"

namespace go {

enum class AgentType { Random, Greedy };

int chooseRandomMove(const Board& b, std::mt19937_64& rng);

// Tromp-Taylor area score heuristic in [-1, 1] from `perspective`.
float evaluateBoardHeuristic(const Board& b, Side perspective);

// Fast tactical greedy rule agent (prefers captures, saving atari, and
// non-eye-filling plays; deterministic).
int chooseGreedyMove(const Board& b);

}  // namespace go
