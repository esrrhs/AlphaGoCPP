#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace go {

constexpr int kBoardSize = 19;
constexpr int kCells = kBoardSize * kBoardSize;  // 361
constexpr int kPassAction = kCells;              // 361
constexpr int kActionSpace = kCells + 1;         // 362
constexpr int kMaxPlies = 400;
constexpr float kDefaultKomi = 7.5f;

enum class Side : int8_t {
    Black = 0,  // moves first
    White = 1,
};

enum Cell : int8_t {
    kEmpty = 0,
    kBlack = 1,
    kWhite = 2,
};

enum class GameResult : int8_t {
    Ongoing = 0,
    BlackWin = 1,
    WhiteWin = 2,
    Draw = 3,
};

inline Side opponentSide(Side s) {
    return s == Side::Black ? Side::White : Side::Black;
}
inline Cell sideCell(Side s) {
    return s == Side::Black ? kBlack : kWhite;
}
inline Cell opponentCell(Cell c) {
    return c == kBlack ? kWhite : (c == kWhite ? kBlack : kEmpty);
}
inline Side winnerSide(GameResult r, bool& hasWinner) {
    if (r == GameResult::BlackWin) { hasWinner = true; return Side::Black; }
    if (r == GameResult::WhiteWin) { hasWinner = true; return Side::White; }
    hasWinner = false;
    return Side::Black;
}

inline bool inBounds(int r, int c) {
    return r >= 0 && r < kBoardSize && c >= 0 && c < kBoardSize;
}
inline int rowOf(int pos) { return pos / kBoardSize; }
inline int colOf(int pos) { return pos % kBoardSize; }
inline int cellIndex(int r, int c) { return r * kBoardSize + c; }

// Canonical action is identity in Go (board is 4-way symmetric; color is
// encoded in feature planes).
inline int canonicalAction(int action, Side) { return action; }

const char* cellChar(Cell c);

// Standard 19x19 Go (Chinese / Tromp-Taylor area scoring, komi 7.5):
// - Black moves first.
// - Full group liberty counting and capture.
// - No suicide, simple ko rule.
// - Ends after 2 consecutive passes or kMaxPlies, scored by Tromp-Taylor area.
// - Full undo() support.
class Board {
public:
    explicit Board(float komi = kDefaultKomi) : komi_(komi) { reset(); }

    void reset();
    void clear();
    void setCell(int pos, Cell c);
    void setToMove(Side s);
    void finalizeSetup();

    Cell at(int pos) const { return cells_[pos]; }
    Cell atRC(int r, int c) const { return cells_[cellIndex(r, c)]; }
    const std::array<Cell, kCells>& cells() const { return cells_; }

    Side toMove() const { return toMove_; }
    float komi() const { return komi_; }
    int koSq() const { return koSq_; }
    int lastAction() const { return lastAction_; }
    int consecutivePasses() const { return consecutivePasses_; }
    int moveCount() const { return moveCount_; }
    GameResult result() const { return result_; }
    bool isTerminal() const { return result_ != GameResult::Ongoing; }

    // Tromp-Taylor area score from Black's perspective:
    // (blackStones + blackTerritory) - (whiteStones + whiteTerritory) - komi.
    float scoreBlack() const;

    bool isLegal(int action) const;
    bool play(int action);
    bool undo();

    void legalMoves(std::vector<int>& out) const { out = legalMoves_; }
    const std::vector<int>& legalMovesRef() const { return legalMoves_; }

    // Count liberties of the group at `pos` (0 if empty).
    int groupLiberties(int pos) const;

    std::string toString() const;

private:
    struct UndoState {
        std::array<Cell, kCells> cells{};
        Side toMove = Side::Black;
        int koSq = -1;
        int lastAction = -1;
        int consecutivePasses = 0;
        int moveCount = 0;
        GameResult result = GameResult::Ongoing;
    };

    bool isLegalPoint(int pos, Side s) const;
    void recomputeLegalMoves();

    std::array<Cell, kCells> cells_{};
    float komi_ = kDefaultKomi;
    Side toMove_ = Side::Black;
    int koSq_ = -1;
    int lastAction_ = -1;
    int consecutivePasses_ = 0;
    int moveCount_ = 0;
    GameResult result_ = GameResult::Ongoing;

    std::vector<int> legalMoves_;
    std::vector<UndoState> undoStack_;
};

}  // namespace go
