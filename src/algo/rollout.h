#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include "algo/mcts.h"
#include "go/features.h"
#include "torch_nn/ppo_models.h"

namespace algo {

constexpr int kObsSize = go::kInputPlanes * go::kCells;  // 800

// On-policy PPO transition (one atomic decision by one seat).
struct Transition {
    std::array<float, kObsSize> obs{};  // [8, 10, 10] canonical side-to-move planes
    std::vector<int> legalActions;      // legal canonical action indices
    int action = -1;                    // chosen canonical action index
    int gameId = -1;                    // unique per (game, seat)
    bool terminal = false;
    float logp = 0.0f;
    float value = 0.0f;
    float reward = 0.0f;
    float adv = 0.0f;
    float ret = 0.0f;
};

struct RolloutStats {
    int games = 0;
    long long blackWins = 0;
    long long whiteWins = 0;
    long long draws = 0;
    long long moves = 0;
    int pureSelfPlayGames = 0;
    long long historicalGames = 0;
    long long ruleGames = 0;
    long long searchGames = 0;
    std::array<long long, 2> transitions{};
    float avgPlies = 0.0f;
};

struct HistoricalActorSnapshot {
    torch_nn::Actor actor{nullptr};
    int update = 0;
};

struct HistoricalPool {
    std::vector<std::shared_ptr<HistoricalActorSnapshot>> recent;
    std::vector<std::shared_ptr<HistoricalActorSnapshot>> archive;

    bool empty() const { return recent.empty() && archive.empty(); }
};

class ActorCriticEvaluator : public Evaluator {
public:
    ActorCriticEvaluator(torch_nn::Actor& actor, torch_nn::Critic& critic);

    void evaluate(const std::vector<go::Board>& boards,
                  std::vector<PolicyArray>& policies,
                  std::vector<float>& values) override;

private:
    torch_nn::Actor& actor_;
    torch_nn::Critic& critic_;
};

struct RolloutConfig {
    int gamesPerUpdate = 128;
    int threads = 2;
    uint64_t seed = 1;
    float gamma = 1.0f;
    float historicalProb = 0.2f;
    const HistoricalPool* historicalPool = nullptr;
    float ruleOpponentProb = 0.2f;
    float searchOpponentProb = 0.0f;
    int searchOppSims = 32;
    int randomOpenPlies = 4;
    bool oracleReward = true;
    float oracleCoef = 0.05f;
};

void collectRollout(torch_nn::Actor& actor, torch_nn::Critic& critic,
                    const RolloutConfig& cfg,
                    std::array<std::vector<Transition>, 2>& out,
                    RolloutStats& stats);

struct MctsSelfPlayConfig {
    int games = 8;
    int simulations = 32;
    float cPuct = 1.5f;
    float fpuReduction = 0.2f;
    int tempMoves = 12;
    float tempFirst = 1.0f;
    float tempAfter = 0.1f;
    int randomOpenPlies = 4;
    uint64_t seed = 1;
};

struct MctsSelfPlayStats {
    int games = 0;
    int positions = 0;
    int blackWins = 0;
    int whiteWins = 0;
    int draws = 0;
    float avgPlies = 0.0f;
};

std::vector<go::Sample> collectMctsSelfPlay(torch_nn::Actor& actor,
                                                  torch_nn::Critic& critic,
                                                  const MctsSelfPlayConfig& cfg,
                                                  MctsSelfPlayStats* stats = nullptr);

}  // namespace algo
