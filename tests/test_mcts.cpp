#include <gtest/gtest.h>

#include <random>

#include "algo/mcts.h"
#include "algo/rollout.h"
#include "go/board.h"
#include "torch_nn/ppo_models.h"

TEST(GoMctsTest, SearchReturnsLegalMove) {
    torch_nn::ModelConfig cfg;
    cfg.channels = 16;
    cfg.blocks = 1;
    cfg.valueHidden = 32;

    torch_nn::Actor actor(cfg);
    torch_nn::Critic critic(cfg);
    algo::ActorCriticEvaluator eval(actor, critic);

    algo::MCTSConfig mcfg;
    mcfg.simulations = 8;
    algo::MCTS mcts(eval, mcfg);

    go::Board b;
    std::mt19937_64 rng(123);
    algo::PolicyArray pol{};
    int action = mcts.search(b, 1.0f, rng, &pol);
    EXPECT_TRUE(b.isLegal(action));

    float pSum = 0.0f;
    for (float v : pol) pSum += v;
    EXPECT_NEAR(pSum, 1.0f, 1e-4f);
}
