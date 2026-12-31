#include "algo/rollout.h"

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <numeric>
#include <thread>
#include <vector>

#include "go/agents.h"

namespace algo {

namespace {

enum class SeatRole : int8_t {
    Current = 0,
    Historical = 1,
    Rule = 2,
    Search = 3,
};

struct ActiveGame {
    go::Board board;
    int gameIdx = 0;
    std::array<SeatRole, 2> roles{SeatRole::Current, SeatRole::Current};
    std::array<std::shared_ptr<HistoricalActorSnapshot>, 2> histSnaps;
    std::array<std::vector<Transition>, 2> tr;
    std::array<float, 2> lastPhi{0.0f, 0.0f};
    std::array<bool, 2> hasLastPhi{false, false};
    bool done = false;
};

torch::Device actorDevice(torch_nn::Actor& actor) {
    auto params = actor->parameters();
    return params.empty() ? torch::kCPU : params[0].device();
}

}  // namespace

ActorCriticEvaluator::ActorCriticEvaluator(torch_nn::Actor& actor, torch_nn::Critic& critic)
    : actor_(actor), critic_(critic) {}

void ActorCriticEvaluator::evaluate(const std::vector<go::Board>& boards,
                                    std::vector<PolicyArray>& policies,
                                    std::vector<float>& values) {
    const int64_t B = static_cast<int64_t>(boards.size());
    policies.assign(B, PolicyArray{});
    values.assign(B, 0.0f);
    if (B == 0) return;

    torch::NoGradGuard ng;
    actor_->eval();
    critic_->eval();
    const torch::Device dev = actorDevice(actor_);

    auto statesCpu = torch::empty(
        {B, go::kInputPlanes, go::kBoardSize, go::kBoardSize},
        torch::kFloat32);
    auto masksCpu = torch::zeros({B, go::kPolicySize}, torch::kFloat32);
    float* sPtr = statesCpu.data_ptr<float>();
    float* mPtr = masksCpu.data_ptr<float>();

    for (int64_t i = 0; i < B; ++i) {
        go::encodeBoard(boards[i], sPtr + i * kObsSize);
        go::encodeLegalMask(boards[i], mPtr + i * go::kPolicySize);
    }

    auto states = statesCpu.to(dev);
    auto masks = masksCpu.to(dev);
    auto logits = actor_->forward(states, masks);
    auto probsCpu = torch::softmax(logits, -1).to(torch::kCPU).contiguous();
    auto valsCpu = critic_->forward(states).squeeze(-1).clamp(-1.0f, 1.0f).to(torch::kCPU).contiguous();

    const float* pPtr = probsCpu.data_ptr<float>();
    const float* vPtr = valsCpu.data_ptr<float>();

    for (int64_t i = 0; i < B; ++i) {
        values[i] = vPtr[i];
        policies[i].fill(0.0f);
        const auto me = boards[i].toMove();
        for (int a : boards[i].legalMovesRef()) {
            const int ca = go::canonicalAction(a, me);
            policies[i][a] = pPtr[i * go::kPolicySize + ca];
        }
    }
}

void collectRollout(torch_nn::Actor& actor, torch_nn::Critic& critic,
                    const RolloutConfig& cfg,
                    std::array<std::vector<Transition>, 2>& out,
                    RolloutStats& stats) {
    out[0].clear();
    out[1].clear();
    stats = RolloutStats{};

    const int nGames = std::max(0, cfg.gamesPerUpdate);
    if (nGames == 0) return;

    torch::NoGradGuard ng;
    actor->eval();
    critic->eval();
    const torch::Device dev = actorDevice(actor);

    std::mt19937_64 rng(cfg.seed);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    std::vector<ActiveGame> games(static_cast<size_t>(nGames));
    const bool hasHist = cfg.historicalPool && !cfg.historicalPool->empty();

    for (int g = 0; g < nGames; ++g) {
        auto& ag = games[g];
        ag.gameIdx = g;
        ag.board.reset();

        // Random opening plies
        if (cfg.randomOpenPlies > 0) {
            int k = 0;
            if (u01(rng) >= 0.25f) {
                std::uniform_int_distribution<int> kd(1, cfg.randomOpenPlies);
                k = kd(rng);
            }
            for (int p = 0; p < k && !ag.board.isTerminal(); ++p) {
                const int a = go::chooseRandomMove(ag.board, rng);
                if (a < 0) break;
                ag.board.play(a);
            }
        }

        // Assign opponent role for one seat
        const float r = u01(rng);
        const int oppSeat = (g & 1);
        if (hasHist && r < cfg.historicalProb) {
            ag.roles[oppSeat] = SeatRole::Historical;
            const auto& pool = *cfg.historicalPool;
            const bool useRecent = !pool.recent.empty() &&
                                   (pool.archive.empty() || u01(rng) < 0.7f);
            const auto& vec = useRecent ? pool.recent : pool.archive;
            std::uniform_int_distribution<size_t> sd(0, vec.size() - 1);
            ag.histSnaps[oppSeat] = vec[sd(rng)];
            ++stats.historicalGames;
        } else if (r < cfg.historicalProb + cfg.ruleOpponentProb) {
            ag.roles[oppSeat] = SeatRole::Rule;
            ++stats.ruleGames;
        } else if (r < cfg.historicalProb + cfg.ruleOpponentProb + cfg.searchOpponentProb) {
            ag.roles[oppSeat] = SeatRole::Search;
            ++stats.searchGames;
        } else {
            ++stats.pureSelfPlayGames;
        }

        if (ag.board.isTerminal()) ag.done = true;
    }

    ActorCriticEvaluator mctsEval(actor, critic);
    MCTSConfig mctsCfg;
    mctsCfg.simulations = cfg.searchOppSims;

    // Step all active games in synchronous batches
    while (true) {
        std::vector<int> curBatch;
        std::vector<int> histBatch;
        bool anyActive = false;

        for (int g = 0; g < nGames; ++g) {
            auto& ag = games[g];
            if (ag.done) continue;
            anyActive = true;
            const int seat = static_cast<int>(ag.board.toMove());
            const SeatRole role = ag.roles[seat];
            if (role == SeatRole::Current) {
                curBatch.push_back(g);
            } else if (role == SeatRole::Historical) {
                histBatch.push_back(g);
            } else if (role == SeatRole::Rule) {
                const int a = go::chooseGreedyMove(ag.board);
                ag.board.play(a);
                if (ag.board.isTerminal()) ag.done = true;
            } else if (role == SeatRole::Search) {
                MCTS mcts(mctsEval, mctsCfg);
                const int a = mcts.search(ag.board, 0.0f, rng);
                ag.board.play(a);
                if (ag.board.isTerminal()) ag.done = true;
            }
        }

        if (!anyActive) break;

        // Batched inference for current policy seats
        if (!curBatch.empty()) {
            const int64_t B = static_cast<int64_t>(curBatch.size());
            auto statesCpu = torch::empty(
                {B, go::kInputPlanes, go::kBoardSize, go::kBoardSize},
                torch::kFloat32);
            auto masksCpu = torch::zeros({B, go::kPolicySize}, torch::kFloat32);
            float* sPtr = statesCpu.data_ptr<float>();
            float* mPtr = masksCpu.data_ptr<float>();

            for (int64_t i = 0; i < B; ++i) {
                const auto& b = games[curBatch[i]].board;
                go::encodeBoard(b, sPtr + i * kObsSize);
                go::encodeLegalMask(b, mPtr + i * go::kPolicySize);
            }

            auto states = statesCpu.to(dev);
            auto masks = masksCpu.to(dev);
            auto logits = actor->forward(states, masks);
            auto logProbs = torch::log_softmax(logits, -1).to(torch::kCPU).contiguous();
            auto probs = torch::softmax(logits, -1).to(torch::kCPU).contiguous();
            auto vals = critic->forward(states).squeeze(-1).to(torch::kCPU).contiguous();

            const float* lpPtr = logProbs.data_ptr<float>();
            const float* pPtr = probs.data_ptr<float>();
            const float* vPtr = vals.data_ptr<float>();

            for (int64_t i = 0; i < B; ++i) {
                auto& ag = games[curBatch[i]];
                const auto me = ag.board.toMove();
                const int seat = static_cast<int>(me);
                const auto& legal = ag.board.legalMovesRef();

                // Sample action from legal probabilities
                std::vector<double> w;
                w.reserve(legal.size());
                std::vector<int> legalCanon;
                legalCanon.reserve(legal.size());
                for (int a : legal) {
                    const int ca = go::canonicalAction(a, me);
                    legalCanon.push_back(ca);
                    w.push_back(static_cast<double>(std::max(0.0f, pPtr[i * go::kPolicySize + ca])));
                }
                std::discrete_distribution<size_t> dist(w.begin(), w.end());
                const size_t pick = dist(rng);
                const int boardAction = legal[pick];
                const int canonAction = legalCanon[pick];

                // PBRS shaping credit for previous step of this seat
                if (cfg.oracleReward && ag.hasLastPhi[seat] && !ag.tr[seat].empty()) {
                    const float curPhi = go::evaluateBoardHeuristic(ag.board, me);
                    ag.tr[seat].back().reward +=
                        (cfg.gamma * curPhi - ag.lastPhi[seat]) * cfg.oracleCoef;
                    ag.lastPhi[seat] = curPhi;
                } else if (cfg.oracleReward) {
                    ag.lastPhi[seat] = go::evaluateBoardHeuristic(ag.board, me);
                    ag.hasLastPhi[seat] = true;
                }

                Transition t;
                std::copy(sPtr + i * kObsSize, sPtr + (i + 1) * kObsSize, t.obs.begin());
                t.legalActions = std::move(legalCanon);
                t.action = canonAction;
                t.gameId = ag.gameIdx * 2 + seat;
                t.logp = lpPtr[i * go::kPolicySize + canonAction];
                t.value = vPtr[i];
                t.reward = 0.0f;
                t.terminal = false;
                ag.tr[seat].push_back(std::move(t));

                ag.board.play(boardAction);
                if (ag.board.isTerminal()) ag.done = true;
            }
        }

        // Historical opponent seats (grouped per snapshot)
        for (int g : histBatch) {
            auto& ag = games[g];
            const auto me = ag.board.toMove();
            const int seat = static_cast<int>(me);
            auto& snap = ag.histSnaps[seat]->actor;
            snap->eval();

            auto sCpu = torch::empty(
                {1, go::kInputPlanes, go::kBoardSize, go::kBoardSize},
                torch::kFloat32);
            auto mCpu = torch::zeros({1, go::kPolicySize}, torch::kFloat32);
            go::encodeBoard(ag.board, sCpu.data_ptr<float>());
            go::encodeLegalMask(ag.board, mCpu.data_ptr<float>());

            const torch::Device sDev = actorDevice(snap);
            auto logits = snap->forward(sCpu.to(sDev), mCpu.to(sDev));
            auto probs = torch::softmax(logits, -1).to(torch::kCPU).contiguous();
            const float* pPtr = probs.data_ptr<float>();

            const auto& legal = ag.board.legalMovesRef();
            std::vector<double> w;
            w.reserve(legal.size());
            for (int a : legal) {
                const int ca = go::canonicalAction(a, me);
                w.push_back(static_cast<double>(std::max(0.0f, pPtr[ca])));
            }
            std::discrete_distribution<size_t> dist(w.begin(), w.end());
            ag.board.play(legal[dist(rng)]);
            if (ag.board.isTerminal()) ag.done = true;
        }
    }

    // Finalize terminal rewards and aggregate stats
    stats.games = nGames;
    for (auto& ag : games) {
        const auto res = ag.board.result();
        if (res == go::GameResult::BlackWin) ++stats.blackWins;
        else if (res == go::GameResult::WhiteWin) ++stats.whiteWins;
        else ++stats.draws;
        stats.moves += ag.board.moveCount();

        for (int seat = 0; seat < 2; ++seat) {
            auto& vec = ag.tr[seat];
            if (vec.empty()) continue;
            float termReward = 0.0f;
            if (res == go::GameResult::BlackWin) termReward = (seat == 0) ? 1.0f : -1.0f;
            else if (res == go::GameResult::WhiteWin) termReward = (seat == 1) ? 1.0f : -1.0f;

            if (cfg.oracleReward && ag.hasLastPhi[seat]) {
                // Terminal potential phi(s_T) = 0
                vec.back().reward += (0.0f - ag.lastPhi[seat]) * cfg.oracleCoef;
            }
            vec.back().reward += termReward;
            vec.back().terminal = true;

            stats.transitions[seat] += static_cast<long long>(vec.size());
            out[seat].insert(out[seat].end(),
                             std::make_move_iterator(vec.begin()),
                             std::make_move_iterator(vec.end()));
        }
    }
    stats.avgPlies = static_cast<float>(stats.moves) / static_cast<float>(std::max(1, nGames));
}

std::vector<go::Sample> collectMctsSelfPlay(torch_nn::Actor& actor,
                                                  torch_nn::Critic& critic,
                                                  const MctsSelfPlayConfig& cfg,
                                                  MctsSelfPlayStats* stats) {
    std::vector<go::Sample> allSamples;
    MctsSelfPlayStats localStats;
    std::mt19937_64 rng(cfg.seed);
    ActorCriticEvaluator eval(actor, critic);

    MCTSConfig mctsCfg;
    mctsCfg.simulations = cfg.simulations;
    mctsCfg.cPuct = cfg.cPuct;
    mctsCfg.fpuReduction = cfg.fpuReduction;
    mctsCfg.addNoise = true;

    for (int g = 0; g < cfg.games; ++g) {
        go::Board b;
        if (cfg.randomOpenPlies > 0) {
            std::uniform_int_distribution<int> kd(0, cfg.randomOpenPlies);
            const int k = kd(rng);
            for (int p = 0; p < k && !b.isTerminal(); ++p) {
                b.play(go::chooseRandomMove(b, rng));
            }
        }

        struct Pending {
            go::Sample sample;
            go::Side side;
        };
        std::vector<Pending> history;

        while (!b.isTerminal()) {
            const float temp = (b.moveCount() < cfg.tempMoves) ? cfg.tempFirst : cfg.tempAfter;
            MCTS mcts(eval, mctsCfg);
            PolicyArray canonPol{};
            const int action = mcts.search(b, temp, rng, &canonPol);
            history.push_back({go::makeSample(b, canonPol, 0.0f), b.toMove()});
            b.play(action);
        }

        const auto res = b.result();
        if (res == go::GameResult::BlackWin) ++localStats.blackWins;
        else if (res == go::GameResult::WhiteWin) ++localStats.whiteWins;
        else ++localStats.draws;
        localStats.avgPlies += static_cast<float>(b.moveCount());

        for (auto& item : history) {
            float v = 0.0f;
            if (res == go::GameResult::BlackWin) v = (item.side == go::Side::Black) ? 1.0f : -1.0f;
            else if (res == go::GameResult::WhiteWin) v = (item.side == go::Side::White) ? 1.0f : -1.0f;
            item.sample.value = v;
            allSamples.push_back(std::move(item.sample));
        }
        ++localStats.games;
    }

    localStats.positions = static_cast<int>(allSamples.size());
    if (localStats.games > 0) localStats.avgPlies /= static_cast<float>(localStats.games);
    if (stats) *stats = localStats;
    return allSamples;
}

}  // namespace algo
