#include "go/board.h"

#include <algorithm>
#include <array>
#include <sstream>

namespace go {

namespace {
constexpr int kDirs[4][2] = {{-1, 0}, {+1, 0}, {0, -1}, {0, +1}};
}  // namespace

const char* cellChar(Cell c) {
    switch (c) {
        case kBlack: return "X";
        case kWhite: return "O";
        default: return ".";
    }
}

void Board::reset() {
    cells_.fill(kEmpty);
    toMove_ = Side::Black;
    koSq_ = -1;
    lastAction_ = -1;
    consecutivePasses_ = 0;
    moveCount_ = 0;
    result_ = GameResult::Ongoing;
    undoStack_.clear();
    recomputeLegalMoves();
}

void Board::clear() {
    reset();
}

void Board::setCell(int pos, Cell c) {
    if (pos >= 0 && pos < kCells) cells_[pos] = c;
}

void Board::setToMove(Side s) {
    toMove_ = s;
}

void Board::finalizeSetup() {
    koSq_ = -1;
    lastAction_ = -1;
    consecutivePasses_ = 0;
    moveCount_ = 0;
    result_ = GameResult::Ongoing;
    undoStack_.clear();
    recomputeLegalMoves();
}

int Board::groupLiberties(int pos) const {
    const Cell color = cells_[pos];
    if (color == kEmpty) return 0;

    std::array<uint8_t, kCells> visited{};
    std::array<uint8_t, kCells> libSeen{};
    std::array<int, kCells> stack{};
    int top = 0;
    stack[top++] = pos;
    visited[pos] = 1;
    int libs = 0;

    while (top > 0) {
        const int cur = stack[--top];
        const int r = rowOf(cur);
        const int c = colOf(cur);
        for (int d = 0; d < 4; ++d) {
            const int nr = r + kDirs[d][0];
            const int nc = c + kDirs[d][1];
            if (!inBounds(nr, nc)) continue;
            const int npos = cellIndex(nr, nc);
            if (cells_[npos] == kEmpty) {
                if (!libSeen[npos]) {
                    libSeen[npos] = 1;
                    ++libs;
                }
            } else if (cells_[npos] == color && !visited[npos]) {
                visited[npos] = 1;
                stack[top++] = npos;
            }
        }
    }
    return libs;
}

bool Board::isLegalPoint(int pos, Side s) const {
    if (pos < 0 || pos >= kCells) return false;
    if (cells_[pos] != kEmpty) return false;
    if (pos == koSq_) return false;

    const Cell me = sideCell(s);
    const Cell opp = opponentCell(me);
    const int r = rowOf(pos);
    const int c = colOf(pos);

    // Fast path: if any neighbor is empty, it has >= 1 liberty -> always legal!
    for (int d = 0; d < 4; ++d) {
        const int nr = r + kDirs[d][0];
        const int nc = c + kDirs[d][1];
        if (inBounds(nr, nc) && cells_[cellIndex(nr, nc)] == kEmpty) return true;
    }

    // Check if it captures any adjacent opponent group (which currently has 1 liberty, i.e., `pos`)
    for (int d = 0; d < 4; ++d) {
        const int nr = r + kDirs[d][0];
        const int nc = c + kDirs[d][1];
        if (!inBounds(nr, nc)) continue;
        const int npos = cellIndex(nr, nc);
        if (cells_[npos] == opp && groupLiberties(npos) == 1) return true;
    }

    // Check if it connects to a friendly group with >= 2 liberties
    for (int d = 0; d < 4; ++d) {
        const int nr = r + kDirs[d][0];
        const int nc = c + kDirs[d][1];
        if (!inBounds(nr, nc)) continue;
        const int npos = cellIndex(nr, nc);
        if (cells_[npos] == me && groupLiberties(npos) >= 2) return true;
    }

    return false;  // suicide
}

void Board::recomputeLegalMoves() {
    legalMoves_.clear();
    if (isTerminal()) return;
    legalMoves_.reserve(kActionSpace);
    for (int pos = 0; pos < kCells; ++pos) {
        if (isLegalPoint(pos, toMove_)) legalMoves_.push_back(pos);
    }
    legalMoves_.push_back(kPassAction);
}

float Board::scoreBlack() const {
    int blackArea = 0;
    int whiteArea = 0;
    std::array<uint8_t, kCells> visited{};
    std::array<int, kCells> stack{};

    for (int pos = 0; pos < kCells; ++pos) {
        if (cells_[pos] == kBlack) {
            ++blackArea;
        } else if (cells_[pos] == kWhite) {
            ++whiteArea;
        } else if (!visited[pos]) {
            int top = 0;
            int count = 0;
            bool touchesBlack = false;
            bool touchesWhite = false;
            stack[top++] = pos;
            visited[pos] = 1;

            while (top > 0) {
                const int cur = stack[--top];
                ++count;
                const int r = rowOf(cur);
                const int c = colOf(cur);
                for (int d = 0; d < 4; ++d) {
                    const int nr = r + kDirs[d][0];
                    const int nc = c + kDirs[d][1];
                    if (!inBounds(nr, nc)) continue;
                    const int npos = cellIndex(nr, nc);
                    if (cells_[npos] == kEmpty) {
                        if (!visited[npos]) {
                            visited[npos] = 1;
                            stack[top++] = npos;
                        }
                    } else if (cells_[npos] == kBlack) {
                        touchesBlack = true;
                    } else {
                        touchesWhite = true;
                    }
                }
            }
            if (touchesBlack && !touchesWhite) blackArea += count;
            else if (touchesWhite && !touchesBlack) whiteArea += count;
        }
    }

    return static_cast<float>(blackArea - whiteArea) - komi_;
}

bool Board::isLegal(int action) const {
    if (isTerminal()) return false;
    return std::binary_search(legalMoves_.begin(), legalMoves_.end(), action);
}

bool Board::play(int action) {
    if (!isLegal(action)) return false;

    UndoState st;
    st.cells = cells_;
    st.toMove = toMove_;
    st.koSq = koSq_;
    st.lastAction = lastAction_;
    st.consecutivePasses = consecutivePasses_;
    st.moveCount = moveCount_;
    st.result = result_;
    undoStack_.push_back(st);

    koSq_ = -1;
    lastAction_ = action;

    if (action == kPassAction) {
        ++consecutivePasses_;
    } else {
        consecutivePasses_ = 0;
        const Cell me = sideCell(toMove_);
        const Cell opp = opponentCell(me);
        cells_[action] = me;

        // Capture any adjacent opponent groups with 0 liberties
        int totalCaptured = 0;
        int singleCapturedSq = -1;
        const int r0 = rowOf(action);
        const int c0 = colOf(action);

        for (int d = 0; d < 4; ++d) {
            const int nr = r0 + kDirs[d][0];
            const int nc = c0 + kDirs[d][1];
            if (!inBounds(nr, nc)) continue;
            const int npos = cellIndex(nr, nc);
            if (cells_[npos] != opp) continue;
            if (groupLiberties(npos) == 0) {
                // Flood-fill remove group
                std::array<int, kCells> stack{};
                int top = 0;
                stack[top++] = npos;
                cells_[npos] = kEmpty;
                while (top > 0) {
                    const int cur = stack[--top];
                    ++totalCaptured;
                    singleCapturedSq = cur;
                    const int cr = rowOf(cur);
                    const int cc = colOf(cur);
                    for (int dd = 0; dd < 4; ++dd) {
                        const int rr = cr + kDirs[dd][0];
                        const int cc2 = cc + kDirs[dd][1];
                        if (!inBounds(rr, cc2)) continue;
                        const int np2 = cellIndex(rr, cc2);
                        if (cells_[np2] == opp) {
                            cells_[np2] = kEmpty;
                            stack[top++] = np2;
                        }
                    }
                }
            }
        }

        // Simple ko: captured exactly 1 stone and placed stone is a single-stone group in atari
        if (totalCaptured == 1 && groupLiberties(action) == 1) {
            int ownNeighbors = 0;
            for (int d = 0; d < 4; ++d) {
                const int nr = r0 + kDirs[d][0];
                const int nc = c0 + kDirs[d][1];
                if (inBounds(nr, nc) && cells_[cellIndex(nr, nc)] == me) ++ownNeighbors;
            }
            if (ownNeighbors == 0) koSq_ = singleCapturedSq;
        }
    }

    ++moveCount_;
    toMove_ = opponentSide(toMove_);

    if (consecutivePasses_ >= 2 || moveCount_ >= kMaxPlies) {
        const float sc = scoreBlack();
        if (sc > 0.0f) result_ = GameResult::BlackWin;
        else if (sc < 0.0f) result_ = GameResult::WhiteWin;
        else result_ = GameResult::Draw;
    }

    recomputeLegalMoves();
    return true;
}

bool Board::undo() {
    if (undoStack_.empty()) return false;
    const UndoState st = undoStack_.back();
    undoStack_.pop_back();
    cells_ = st.cells;
    toMove_ = st.toMove;
    koSq_ = st.koSq;
    lastAction_ = st.lastAction;
    consecutivePasses_ = st.consecutivePasses;
    moveCount_ = st.moveCount;
    result_ = st.result;
    recomputeLegalMoves();
    return true;
}

std::string Board::toString() const {
    std::ostringstream oss;
    for (int r = 0; r < kBoardSize; ++r) {
        for (int c = 0; c < kBoardSize; ++c) {
            oss << cellChar(atRC(r, c)) << ' ';
        }
        oss << '\n';
    }
    oss << "toMove=" << (toMove_ == Side::Black ? "B" : "W")
        << " plies=" << moveCount_
        << " scoreB=" << scoreBlack();
    return oss.str();
}

}  // namespace go
