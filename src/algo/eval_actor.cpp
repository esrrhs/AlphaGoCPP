#include "algo/eval_actor.h"

#include <torch/torch.h>

#include <filesystem>
#include <fstream>
#include <limits>

#include "algo/rollout.h"
#include "go/agents.h"
#include "go/features.h"

namespace algo {

namespace {

torch::Device deviceOf(torch_nn::Actor& actor) {
    auto p = actor->parameters();
    return p.empty() ? torch::kCPU : p[0].device();
}

}  // namespace

int greedyActorMove(torch_nn::Actor& actor, const go::Board& board) {
    const auto& legal = board.legalMovesRef();
    if (legal.empty()) return -1;
    if (legal.size() == 1) return legal[0];

    torch::NoGradGuard ng;
    actor->eval();
    const torch::Device dev = deviceOf(actor);

    auto sCpu = torch::empty(
        {1, go::kInputPlanes, go::kBoardSize, go::kBoardSize},
        torch::kFloat32);
    auto mCpu = torch::zeros({1, go::kPolicySize}, torch::kFloat32);
    go::encodeBoard(board, sCpu.data_ptr<float>());
    go::encodeLegalMask(board, mCpu.data_ptr<float>());

    auto logits = actor->forward(sCpu.to(dev), mCpu.to(dev)).to(torch::kCPU).contiguous();
    const float* ptr = logits.data_ptr<float>();

    const auto me = board.toMove();
    int bestAction = legal[0];
    float bestLogit = -std::numeric_limits<float>::infinity();
    for (int a : legal) {
        const int ca = go::canonicalAction(a, me);
        if (ptr[ca] > bestLogit) {
            bestLogit = ptr[ca];
            bestAction = a;
        }
    }
    return bestAction;
}

int mctsActorCriticMove(torch_nn::Actor& actor, torch_nn::Critic& critic,
                        const go::Board& board, const MCTSConfig& mctsCfg,
                        std::mt19937_64& rng) {
    ActorCriticEvaluator eval(actor, critic);
    MCTS mcts(eval, mctsCfg);
    return mcts.search(board, 0.0f, rng);
}

torch_nn::Actor cloneActor(torch_nn::Actor& src) {
    torch_nn::Actor dst(src->config);
    dst->to(deviceOf(src));
    torch_nn::copyActorParameters(src, dst);
    return dst;
}

torch_nn::Critic cloneCritic(torch_nn::Critic& src) {
    torch_nn::Critic dst(src->config);
    auto p = src->parameters();
    dst->to(p.empty() ? torch::kCPU : p[0].device());
    torch_nn::copyCriticParameters(src, dst);
    return dst;
}

ActorEvalResult evaluateActorAgainstGreedy(torch_nn::Actor& actor,
                                           const ActorEvalConfig& cfg) {
    ActorEvalResult res;
    res.ok = true;
    res.games = cfg.games;
    std::mt19937_64 rng(cfg.seed);
    long long totalPlies = 0;

    for (int g = 0; g < cfg.games; ++g) {
        go::Board b;
        const go::Side actorSide = (g % 2 == 0) ? go::Side::Black : go::Side::White;
        if (cfg.randomOpenPlies > 0) {
            for (int p = 0; p < cfg.randomOpenPlies && !b.isTerminal(); ++p) {
                b.play(go::chooseRandomMove(b, rng));
            }
        }
        while (!b.isTerminal() && b.moveCount() < cfg.maxPlies) {
            const int a = (b.toMove() == actorSide)
                              ? greedyActorMove(actor, b)
                              : go::chooseGreedyMove(b);
            if (!b.play(a)) break;
        }
        totalPlies += b.moveCount();
        bool hasW = false;
        const auto w = go::winnerSide(b.result(), hasW);
        if (!hasW) ++res.draws;
        else if (w == actorSide) ++res.wins;
        else ++res.losses;
    }

    if (res.games > 0) {
        res.score = (static_cast<double>(res.wins) + 0.5 * static_cast<double>(res.draws)) /
                    static_cast<double>(res.games);
        res.avgPlies = static_cast<double>(totalPlies) / static_cast<double>(res.games);
    }
    return res;
}

ActorEvalResult evaluateActorAgainstActor(torch_nn::Actor& actorA,
                                          torch_nn::Actor& actorB,
                                          const ActorEvalConfig& cfg) {
    ActorEvalResult res;
    res.ok = true;
    res.games = cfg.games;
    std::mt19937_64 rng(cfg.seed);
    long long totalPlies = 0;

    for (int g = 0; g < cfg.games; ++g) {
        go::Board b;
        const go::Side sideA = (g % 2 == 0) ? go::Side::Black : go::Side::White;
        if (cfg.randomOpenPlies > 0) {
            for (int p = 0; p < cfg.randomOpenPlies && !b.isTerminal(); ++p) {
                b.play(go::chooseRandomMove(b, rng));
            }
        }
        while (!b.isTerminal() && b.moveCount() < cfg.maxPlies) {
            const int a = (b.toMove() == sideA)
                              ? greedyActorMove(actorA, b)
                              : greedyActorMove(actorB, b);
            if (!b.play(a)) break;
        }
        totalPlies += b.moveCount();
        bool hasW = false;
        const auto w = go::winnerSide(b.result(), hasW);
        if (!hasW) ++res.draws;
        else if (w == sideA) ++res.wins;
        else ++res.losses;
    }

    if (res.games > 0) {
        res.score = (static_cast<double>(res.wins) + 0.5 * static_cast<double>(res.draws)) /
                    static_cast<double>(res.games);
        res.avgPlies = static_cast<double>(totalPlies) / static_cast<double>(res.games);
    }
    return res;
}

void appendActorEvalCsv(const ActorEvalConfig& cfg, const ActorEvalResult& res) {
    if (cfg.csvPath.empty()) return;
    const bool exists = std::filesystem::exists(cfg.csvPath);
    std::filesystem::path p(cfg.csvPath);
    if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
    std::ofstream ofs(cfg.csvPath, std::ios::app);
    if (!exists) {
        ofs << "update,elapsed_min,label,games,wins,draws,losses,score,avg_plies\n";
    }
    ofs << cfg.update << ','
        << cfg.elapsedMinutes << ','
        << cfg.label << ','
        << res.games << ','
        << res.wins << ','
        << res.draws << ','
        << res.losses << ','
        << res.score << ','
        << res.avgPlies << '\n';
}

}  // namespace algo
