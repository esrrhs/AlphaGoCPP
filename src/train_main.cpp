#include <torch/torch.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "algo/eval_actor.h"
#include "algo/rollout.h"
#include "go/board.h"
#include "torch_nn/checkpoint.h"
#include "torch_nn/ppo_learner.h"
#include "torch_nn/ppo_models.h"
#include "torch_nn/tensor_bridge.h"

namespace {

struct TrainArgs {
    std::string backend = "cpu";
    int threads = 2;
    int torchThreads = 2;
    int updates = 100000;
    int channels = 32;
    int blocks = 3;
    int valueHidden = 64;
    int games = 128;
    int epochs = 2;
    int mb = 2048;
    float lr = 3e-4f;
    float clip = 0.2f;
    float ent = 0.02f;
    float gamma = 1.0f;
    float lambda = 0.95f;
    float targetKl = 0.03f;
    bool oracleReward = true;
    float oracleCoef = 0.05f;
    int poolSize = 16;
    int archiveSize = 16;
    int poolEvery = 20;
    float historicalProb = 0.15f;
    float ruleOpponentProb = 0.25f;
    float searchOppProb = 0.0f;
    int searchOppSims = 32;
    int randomOpenPlies = 4;
    std::string outDir = "ckpt_ppo";
    std::string resumeDir;
    int evalEvery = 25;
    int evalGames = 40;
    int snapshotEvery = 50;
    uint64_t seed = 1;
};

TrainArgs parseArgs(int argc, char** argv) {
    TrainArgs a;
    auto nextStr = [&](int& i) -> std::string {
        return (i + 1 < argc) ? std::string(argv[++i]) : std::string();
    };
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "--backend") a.backend = nextStr(i);
        else if (k == "--threads") a.threads = std::stoi(nextStr(i));
        else if (k == "--torch-threads") a.torchThreads = std::stoi(nextStr(i));
        else if (k == "--updates") a.updates = std::stoi(nextStr(i));
        else if (k == "--channels") a.channels = std::stoi(nextStr(i));
        else if (k == "--blocks") a.blocks = std::stoi(nextStr(i));
        else if (k == "--value-hidden") a.valueHidden = std::stoi(nextStr(i));
        else if (k == "--games") a.games = std::stoi(nextStr(i));
        else if (k == "--epochs") a.epochs = std::stoi(nextStr(i));
        else if (k == "--mb") a.mb = std::stoi(nextStr(i));
        else if (k == "--lr") a.lr = std::stof(nextStr(i));
        else if (k == "--clip") a.clip = std::stof(nextStr(i));
        else if (k == "--ent") a.ent = std::stof(nextStr(i));
        else if (k == "--gamma") a.gamma = std::stof(nextStr(i));
        else if (k == "--lambda") a.lambda = std::stof(nextStr(i));
        else if (k == "--target-kl") a.targetKl = std::stof(nextStr(i));
        else if (k == "--oracle-reward") a.oracleReward = true;
        else if (k == "--no-oracle-reward") a.oracleReward = false;
        else if (k == "--oracle-coef") a.oracleCoef = std::stof(nextStr(i));
        else if (k == "--pool-size") a.poolSize = std::stoi(nextStr(i));
        else if (k == "--archive-size") a.archiveSize = std::stoi(nextStr(i));
        else if (k == "--pool-every") a.poolEvery = std::stoi(nextStr(i));
        else if (k == "--historical-prob") a.historicalProb = std::stof(nextStr(i));
        else if (k == "--rule-opponent-prob") a.ruleOpponentProb = std::stof(nextStr(i));
        else if (k == "--search-opp-prob") a.searchOppProb = std::stof(nextStr(i));
        else if (k == "--search-opp-sims") a.searchOppSims = std::stoi(nextStr(i));
        else if (k == "--random-open-plies") a.randomOpenPlies = std::stoi(nextStr(i));
        else if (k == "--out") a.outDir = nextStr(i);
        else if (k == "--resume") a.resumeDir = nextStr(i);
        else if (k == "--eval-every") a.evalEvery = std::stoi(nextStr(i));
        else if (k == "--eval-games") a.evalGames = std::stoi(nextStr(i));
        else if (k == "--snapshot-every") a.snapshotEvery = std::stoi(nextStr(i));
        else if (k == "--seed") a.seed = std::stoull(nextStr(i));
    }
    return a;
}

void savePpoCheckpoint(const std::string& dir, int update,
                       const torch_nn::PPOLearner& learner, uint64_t seed) {
    std::filesystem::create_directories(dir);
    learner.actor->save(dir + "/actor.pt");
    learner.critic->save(dir + "/critic.pt");
    learner.saveOptimizer(dir + "/opt.pt");
    std::ofstream ofs(dir + "/meta.txt");
    ofs << "update " << update << "\n"
        << "channels " << learner.actor->config.channels << "\n"
        << "blocks " << learner.actor->config.blocks << "\n"
        << "value_hidden " << learner.actor->config.valueHidden << "\n"
        << "seed " << seed << "\n";
}

bool isPowerOfTwoOrHundred(int u) {
    if (u <= 0) return false;
    if (u % 100 == 0) return true;
    return (u & (u - 1)) == 0;
}

}  // namespace

int main(int argc, char** argv) {
    TrainArgs args = parseArgs(argc, argv);

    torch::set_num_threads(args.torchThreads);
    torch::manual_seed(args.seed);

    torch::Device device(torch::kCPU);
    if (args.backend == "cuda" && torch::cuda::is_available()) {
        device = torch::Device(torch::kCUDA);
    }

    torch_nn::ModelConfig mcfg;
    mcfg.channels = args.channels;
    mcfg.blocks = args.blocks;
    mcfg.valueHidden = args.valueHidden;

    int startUpdate = 1;
    if (!args.resumeDir.empty()) {
        torch_nn::CheckpointMeta meta;
        if (torch_nn::readMeta(args.resumeDir, meta)) {
            mcfg = meta.config;
            startUpdate = static_cast<int>(meta.update) + 1;
        }
    }

    torch_nn::Actor actor(mcfg);
    torch_nn::Critic critic(mcfg);

    torch_nn::PPOConfig pcfg;
    pcfg.lr = args.lr;
    pcfg.clip = args.clip;
    pcfg.entCoef = args.ent;
    pcfg.epochs = args.epochs;
    pcfg.minibatch = args.mb;
    pcfg.targetKL = args.targetKl;

    torch_nn::PPOLearner learner(actor, critic, pcfg, device);

    if (!args.resumeDir.empty()) {
        learner.actor->load(args.resumeDir + "/actor.pt");
        learner.critic->load(args.resumeDir + "/critic.pt");
        if (std::filesystem::exists(args.resumeDir + "/opt.pt.actor")) {
            learner.loadOptimizer(args.resumeDir + "/opt.pt");
        }
        std::cout << "[resume] loaded checkpoint from " << args.resumeDir
                  << ", starting at update " << startUpdate << "\n";
    }

    std::filesystem::create_directories(args.outDir);
    const std::string metricsCsv = args.outDir + "/train_metrics.csv";
    if (!std::filesystem::exists(metricsCsv)) {
        std::ofstream ofs(metricsCsv);
        ofs << "update,elapsed_min,games,transitions,avg_plies,black_wins,white_wins,draws,"
               "pg_loss,v_loss,entropy,kl,clip_frac,epochs\n";
    }

    algo::HistoricalPool pool;
    const auto t0 = std::chrono::steady_clock::now();

    for (int u = startUpdate; u <= args.updates; ++u) {
        algo::RolloutConfig rcfg;
        rcfg.gamesPerUpdate = args.games;
        rcfg.threads = args.threads;
        rcfg.seed = args.seed + static_cast<uint64_t>(u) * 1000003ULL;
        rcfg.gamma = args.gamma;
        rcfg.historicalProb = args.historicalProb;
        rcfg.historicalPool = &pool;
        rcfg.ruleOpponentProb = args.ruleOpponentProb;
        rcfg.searchOpponentProb = args.searchOppProb;
        rcfg.searchOppSims = args.searchOppSims;
        rcfg.randomOpenPlies = args.randomOpenPlies;
        rcfg.oracleReward = args.oracleReward;
        rcfg.oracleCoef = args.oracleCoef;

        std::array<std::vector<algo::Transition>, 2> seatTr;
        algo::RolloutStats rstats;
        algo::collectRollout(learner.actor, learner.critic, rcfg, seatTr, rstats);

        std::vector<algo::Transition> merged;
        merged.reserve(seatTr[0].size() + seatTr[1].size());
        merged.insert(merged.end(),
                      std::make_move_iterator(seatTr[0].begin()),
                      std::make_move_iterator(seatTr[0].end()));
        merged.insert(merged.end(),
                      std::make_move_iterator(seatTr[1].begin()),
                      std::make_move_iterator(seatTr[1].end()));

        auto batch = torch_nn::transitionsToBatch(merged, args.gamma, args.lambda, device);
        auto pstats = learner.update(batch);

        const double elapsedMin =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 60.0;

        std::cout << "[u" << u << "] games=" << rstats.games
                  << " tr=" << merged.size()
                  << " plies=" << std::fixed << std::setprecision(1) << rstats.avgPlies
                  << " W/B/D=" << rstats.blackWins << "/" << rstats.whiteWins << "/" << rstats.draws
                  << " pg=" << std::setprecision(4) << pstats.pgLoss
                  << " vf=" << pstats.vLoss
                  << " ent=" << pstats.entropy
                  << " kl=" << pstats.kl
                  << " clip=" << pstats.clipFraction << "\n";

        {
            std::ofstream ofs(metricsCsv, std::ios::app);
            ofs << u << ',' << elapsedMin << ',' << rstats.games << ',' << merged.size() << ','
                << rstats.avgPlies << ',' << rstats.blackWins << ',' << rstats.whiteWins << ','
                << rstats.draws << ',' << pstats.pgLoss << ',' << pstats.vLoss << ','
                << pstats.entropy << ',' << pstats.kl << ',' << pstats.clipFraction << ','
                << pstats.epochsCompleted << '\n';
        }

        if (args.poolEvery > 0 && (u % args.poolEvery == 0)) {
            auto snap = std::make_shared<algo::HistoricalActorSnapshot>();
            snap->actor = algo::cloneActor(learner.actor);
            snap->update = u;
            pool.recent.push_back(snap);
            if (static_cast<int>(pool.recent.size()) > args.poolSize) {
                pool.recent.erase(pool.recent.begin());
            }
            if (isPowerOfTwoOrHundred(u)) {
                pool.archive.push_back(snap);
                if (static_cast<int>(pool.archive.size()) > args.archiveSize) {
                    pool.archive.erase(pool.archive.begin());
                }
            }
        }

        if (args.snapshotEvery > 0 && (u % args.snapshotEvery == 0)) {
            savePpoCheckpoint(args.outDir, u, learner, args.seed);
        }

        if (args.evalEvery > 0 && (u % args.evalEvery == 0)) {
            algo::ActorEvalConfig ecfg;
            ecfg.games = args.evalGames;
            ecfg.seed = args.seed + static_cast<uint64_t>(u) * 7919ULL;
            ecfg.csvPath = args.outDir + "/eval_vs_greedy.csv";
            ecfg.label = "greedy";
            ecfg.update = u;
            ecfg.elapsedMinutes = elapsedMin;
            ecfg.randomOpenPlies = args.randomOpenPlies;
            auto eres = algo::evaluateActorAgainstGreedy(learner.actor, ecfg);
            algo::appendActorEvalCsv(ecfg, eres);
            std::cout << "  [eval u" << u << " vs greedy] W/D/L="
                      << eres.wins << "/" << eres.draws << "/" << eres.losses
                      << " score=" << std::setprecision(3) << eres.score
                      << " avg_plies=" << std::setprecision(1) << eres.avgPlies << "\n";
        }
    }

    savePpoCheckpoint(args.outDir, args.updates, learner, args.seed);
    return 0;
}
