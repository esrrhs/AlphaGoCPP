#include "algo/mcts.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace algo {

MCTS::MCTS(Evaluator& eval, const MCTSConfig& cfg) : eval_(eval), cfg_(cfg) {}

int MCTS::search(const go::Board& rootBoard, float temperature,
                 std::mt19937_64& rng, PolicyArray* outCanonicalPolicy) {
    const auto& legal = rootBoard.legalMovesRef();
    if (legal.empty()) return -1;
    if (legal.size() == 1 && !outCanonicalPolicy) return legal[0];

    std::vector<Node> nodes;
    nodes.reserve(static_cast<size_t>(cfg_.simulations) * 8 + 64);

    Node root;
    root.sideToMove = rootBoard.toMove();
    nodes.push_back(root);

    auto expand = [&](int nodeIdx, const go::Board& b) -> float {
        if (b.isTerminal()) {
            bool hasW = false;
            const auto w = go::winnerSide(b.result(), hasW);
            if (!hasW) return 0.0f;
            return (w == b.toMove()) ? 1.0f : -1.0f;
        }
        std::vector<go::Board> batch = {b};
        std::vector<PolicyArray> pols;
        std::vector<float> vals;
        eval_.evaluate(batch, pols, vals);

        const auto& moves = b.legalMovesRef();
        float pSum = 0.0f;
        for (int a : moves) pSum += pols[0][a];

        nodes[nodeIdx].expanded = true;
        nodes[nodeIdx].children.reserve(moves.size());
        for (int a : moves) {
            Node ch;
            ch.action = a;
            ch.parent = nodeIdx;
            ch.prior = (pSum > 1e-8f) ? (pols[0][a] / pSum)
                                      : (1.0f / static_cast<float>(moves.size()));
            const int chIdx = static_cast<int>(nodes.size());
            nodes.push_back(ch);
            nodes[nodeIdx].children.push_back(chIdx);
        }
        return vals[0];
    };

    expand(0, rootBoard);

    if (cfg_.addNoise && !nodes[0].children.empty()) {
        std::gamma_distribution<float> gammaDist(cfg_.dirichletAlpha, 1.0f);
        std::vector<float> noise(nodes[0].children.size());
        float nSum = 0.0f;
        for (float& x : noise) {
            x = gammaDist(rng);
            nSum += x;
        }
        if (nSum > 1e-8f) {
            for (size_t i = 0; i < nodes[0].children.size(); ++i) {
                auto& ch = nodes[nodes[0].children[i]];
                ch.prior = (1.0f - cfg_.dirichletEps) * ch.prior +
                           cfg_.dirichletEps * (noise[i] / nSum);
            }
        }
    }

    for (int sim = 0; sim < cfg_.simulations; ++sim) {
        go::Board b = rootBoard;
        int cur = 0;

        while (nodes[cur].expanded && !nodes[cur].children.empty()) {
            const float sqrtN = std::sqrt(static_cast<float>(std::max(1, nodes[cur].visits)));
            const float parentQ = nodes[cur].qValue();
            const float fpu = parentQ - cfg_.fpuReduction;

            int bestChild = nodes[cur].children[0];
            float bestScore = -std::numeric_limits<float>::infinity();
            for (int chIdx : nodes[cur].children) {
                const Node& ch = nodes[chIdx];
                // If child has the same sideToMove (mid-capture), don't negate Q.
                float q = (ch.visits > 0) ? ch.qValue() : fpu;
                if (ch.visits > 0 && ch.sideToMove != nodes[cur].sideToMove) {
                    q = -q;
                }
                const float u = cfg_.cPuct * ch.prior * sqrtN / (1.0f + static_cast<float>(ch.visits));
                const float score = q + u;
                if (score > bestScore) {
                    bestScore = score;
                    bestChild = chIdx;
                }
            }
            cur = bestChild;
            b.play(nodes[cur].action);
            nodes[cur].sideToMove = b.toMove();
        }

        const float leafVal = expand(cur, b);
        const go::Side leafSide = b.toMove();

        // Backpropagate with sign relative to each node's sideToMove.
        int back = cur;
        while (back >= 0) {
            nodes[back].visits += 1;
            const float signedVal = (nodes[back].sideToMove == leafSide) ? leafVal : -leafVal;
            nodes[back].valueSum += signedVal;
            back = nodes[back].parent;
        }
    }

    if (outCanonicalPolicy) {
        outCanonicalPolicy->fill(0.0f);
        float totalVisits = 0.0f;
        for (int chIdx : nodes[0].children) {
            totalVisits += static_cast<float>(nodes[chIdx].visits);
        }
        const auto me = rootBoard.toMove();
        for (int chIdx : nodes[0].children) {
            const int ca = go::canonicalAction(nodes[chIdx].action, me);
            (*outCanonicalPolicy)[ca] =
                (totalVisits > 0.0f) ? (static_cast<float>(nodes[chIdx].visits) / totalVisits)
                                     : (1.0f / static_cast<float>(nodes[0].children.size()));
        }
    }

    if (temperature <= 1e-3f) {
        int bestChild = nodes[0].children[0];
        for (int chIdx : nodes[0].children) {
            if (nodes[chIdx].visits > nodes[bestChild].visits) bestChild = chIdx;
        }
        return nodes[bestChild].action;
    }

    std::vector<double> weights;
    weights.reserve(nodes[0].children.size());
    for (int chIdx : nodes[0].children) {
        weights.push_back(std::pow(static_cast<double>(std::max(1, nodes[chIdx].visits)),
                                   1.0 / static_cast<double>(temperature)));
    }
    std::discrete_distribution<size_t> dist(weights.begin(), weights.end());
    return nodes[nodes[0].children[dist(rng)]].action;
}

}  // namespace algo
