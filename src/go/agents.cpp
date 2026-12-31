#include "go/agents.h"

#include <cmath>
#include <limits>

namespace go {

namespace {
constexpr int kDirs[4][2] = {{-1, 0}, {+1, 0}, {0, -1}, {0, +1}};

bool isSimpleOwnEye(const Board& b, int pos, Cell me) {
    if (pos < 0 || pos >= kCells) return false;
    const int r = rowOf(pos);
    const int c = colOf(pos);
    for (int d = 0; d < 4; ++d) {
        const int nr = r + kDirs[d][0];
        const int nc = c + kDirs[d][1];
        if (!inBounds(nr, nc)) continue;
        if (b.atRC(nr, nc) != me) return false;
    }
    return true;
}
}  // namespace

int chooseRandomMove(const Board& b, std::mt19937_64& rng) {
    const auto& moves = b.legalMovesRef();
    if (moves.empty()) return -1;
    std::uniform_int_distribution<size_t> dist(0, moves.size() - 1);
    return moves[dist(rng)];
}

float evaluateBoardHeuristic(const Board& b, Side perspective) {
    if (b.isTerminal()) {
        bool hasW = false;
        const Side w = winnerSide(b.result(), hasW);
        if (!hasW) return 0.0f;
        return (w == perspective) ? 1.0f : -1.0f;
    }
    const float scB = b.scoreBlack();
    const float diff = (perspective == Side::Black) ? scB : -scB;
    return std::tanh(diff / 20.0f);
}

int chooseGreedyMove(const Board& b) {
    const auto& moves = b.legalMovesRef();
    if (moves.empty()) return -1;
    if (moves.size() == 1) return moves[0];

    const Cell me = sideCell(b.toMove());
    const Cell opp = opponentCell(me);

    int bestMove = kPassAction;
    float bestScore = -std::numeric_limits<float>::infinity();

    for (int a : moves) {
        if (a == kPassAction) continue;
        if (isSimpleOwnEye(b, a, me)) continue;

        const int r = rowOf(a);
        const int c = colOf(a);
        float score = 0.0f;

        // Distance to 3rd/4th line preference in opening
        const int drEdge = std::min(r, kBoardSize - 1 - r);
        const int dcEdge = std::min(c, kBoardSize - 1 - c);
        if (drEdge >= 2 && drEdge <= 4 && dcEdge >= 2 && dcEdge <= 4) score += 0.5f;

        for (int d = 0; d < 4; ++d) {
            const int nr = r + kDirs[d][0];
            const int nc = c + kDirs[d][1];
            if (!inBounds(nr, nc)) continue;
            const int npos = cellIndex(nr, nc);
            if (b.at(npos) == opp) {
                const int libs = b.groupLiberties(npos);
                if (libs == 1) score += 10.0f;       // immediate capture
                else if (libs == 2) score += 2.0f;   // put in atari
                else score += 0.3f;
            } else if (b.at(npos) == me) {
                const int libs = b.groupLiberties(npos);
                if (libs == 1) score += 6.0f;        // save own atari
                else score += 0.1f;
            }
        }

        if (score > bestScore) {
            bestScore = score;
            bestMove = a;
        }
    }
    return bestMove;
}

}  // namespace go
