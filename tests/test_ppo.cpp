#include <gtest/gtest.h>

#include "algo/eval_actor.h"
#include "algo/rollout.h"
#include "torch_nn/ppo_learner.h"
#include "torch_nn/ppo_models.h"
#include "torch_nn/tensor_bridge.h"

TEST(GoPpoTest, RolloutAndLearnerStep) {
    torch_nn::ModelConfig mcfg;
    mcfg.channels = 16;
    mcfg.blocks = 1;
    mcfg.valueHidden = 32;

    torch_nn::Actor actor(mcfg);
    torch_nn::Critic critic(mcfg);

    torch_nn::PPOConfig pcfg;
    pcfg.epochs = 1;
    pcfg.minibatch = 64;
    torch_nn::PPOLearner learner(actor, critic, pcfg, torch::kCPU);

    algo::RolloutConfig rcfg;
    rcfg.gamesPerUpdate = 2;
    rcfg.seed = 7;
    rcfg.historicalProb = 0.0f;
    rcfg.ruleOpponentProb = 0.0f;
    rcfg.randomOpenPlies = 2;

    std::array<std::vector<algo::Transition>, 2> seatTr;
    algo::RolloutStats rstats;
    algo::collectRollout(learner.actor, learner.critic, rcfg, seatTr, rstats);

    EXPECT_EQ(rstats.games, 2);
    EXPECT_GT(seatTr[0].size() + seatTr[1].size(), 0u);

    std::vector<algo::Transition> merged;
    merged.insert(merged.end(), seatTr[0].begin(), seatTr[0].end());
    merged.insert(merged.end(), seatTr[1].begin(), seatTr[1].end());

    auto batch = torch_nn::transitionsToBatch(merged, 1.0f, 0.95f, torch::kCPU);
    auto pstats = learner.update(batch);
    EXPECT_GE(pstats.epochsCompleted, 1);
    EXPECT_GT(pstats.entropy, 0.0);

    algo::ActorEvalConfig ecfg;
    ecfg.games = 1;
    ecfg.seed = 11;
    ecfg.randomOpenPlies = 2;
    ecfg.maxPlies = 40;
    auto eres = algo::evaluateActorAgainstGreedy(learner.actor, ecfg);
    EXPECT_TRUE(eres.ok);
    EXPECT_EQ(eres.games, 1);
}
