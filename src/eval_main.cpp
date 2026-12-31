#include <torch/torch.h>

#include <iomanip>
#include <iostream>
#include <string>

#include "algo/eval_actor.h"
#include "torch_nn/checkpoint.h"
#include "torch_nn/ppo_models.h"

int main(int argc, char** argv) {
    std::string ckptDir;
    std::string oppCkptDir;
    std::string opponent = "greedy";
    std::string csvPath;
    int games = 100;
    int randomOpenPlies = 4;
    int update = 0;
    uint64_t seed = 1;

    auto nextStr = [&](int& i) -> std::string {
        return (i + 1 < argc) ? std::string(argv[++i]) : std::string();
    };
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "--ckpt") ckptDir = nextStr(i);
        else if (k == "--opp-ckpt") oppCkptDir = nextStr(i);
        else if (k == "--opponent") opponent = nextStr(i);
        else if (k == "--games") games = std::stoi(nextStr(i));
        else if (k == "--random-open-plies") randomOpenPlies = std::stoi(nextStr(i));
        else if (k == "--csv") csvPath = nextStr(i);
        else if (k == "--update") update = std::stoi(nextStr(i));
        else if (k == "--seed") seed = std::stoull(nextStr(i));
    }

    if (ckptDir.empty()) {
        std::cerr << "Usage: alphago_eval --ckpt <dir> [--opponent greedy|ckpt] "
                     "[--opp-ckpt <dir>] [--games 100] [--seed 1]\n";
        return 1;
    }

    torch_nn::CheckpointMeta meta;
    if (!torch_nn::readMeta(ckptDir, meta)) {
        std::cerr << "Failed to read meta.txt from " << ckptDir << "\n";
        return 1;
    }
    torch_nn::Actor actor(meta.config);
    actor->load(ckptDir + "/actor.pt");

    algo::ActorEvalConfig ecfg;
    ecfg.games = games;
    ecfg.seed = seed;
    ecfg.csvPath = csvPath;
    ecfg.label = opponent;
    ecfg.update = update > 0 ? update : static_cast<int>(meta.update);
    ecfg.randomOpenPlies = randomOpenPlies;

    algo::ActorEvalResult res;
    if (opponent == "greedy") {
        res = algo::evaluateActorAgainstGreedy(actor, ecfg);
    } else if (opponent == "ckpt") {
        torch_nn::CheckpointMeta oppMeta;
        if (oppCkptDir.empty() || !torch_nn::readMeta(oppCkptDir, oppMeta)) {
            std::cerr << "Failed to read meta.txt from --opp-ckpt " << oppCkptDir << "\n";
            return 1;
        }
        torch_nn::Actor oppActor(oppMeta.config);
        oppActor->load(oppCkptDir + "/actor.pt");
        res = algo::evaluateActorAgainstActor(actor, oppActor, ecfg);
    } else {
        std::cerr << "Unknown opponent: " << opponent << "\n";
        return 1;
    }

    algo::appendActorEvalCsv(ecfg, res);
    std::cout << "Eval vs " << opponent << " (" << res.games << " games): "
              << "W=" << res.wins << " D=" << res.draws << " L=" << res.losses
              << " score=" << std::fixed << std::setprecision(3) << res.score
              << " avg_plies=" << std::setprecision(1) << res.avgPlies << "\n";
    return 0;
}
