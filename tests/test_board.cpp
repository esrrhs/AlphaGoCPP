#include <gtest/gtest.h>

#include <random>

#include "go/agents.h"
#include "go/board.h"

using namespace go;

TEST(GoBoardTest, InitialPosition) {
    Board b;
    EXPECT_EQ(b.toMove(), Side::Black);
    EXPECT_FALSE(b.isTerminal());
    // 361 board points + 1 pass = 362 legal moves
    EXPECT_EQ(b.legalMovesRef().size(), 362u);
}

TEST(GoBoardTest, CaptureSuicideAndKo) {
    Board b;
    // Set up a Ko shape around (1,1) and (1,2):
    //   . B W .
    //   B W . W
    //   . B W .
    b.setCell(cellIndex(0, 1), kBlack);
    b.setCell(cellIndex(1, 0), kBlack);
    b.setCell(cellIndex(2, 1), kBlack);
    b.setCell(cellIndex(1, 1), kWhite);

    b.setCell(cellIndex(0, 2), kWhite);
    b.setCell(cellIndex(1, 3), kWhite);
    b.setCell(cellIndex(2, 2), kWhite);
    b.setToMove(Side::Black);
    b.finalizeSetup();

    // Black plays (1,2) -> captures White stone at (1,1), sets ko at (1,1)
    const int capMove = cellIndex(1, 2);
    ASSERT_TRUE(b.isLegal(capMove));
    ASSERT_TRUE(b.play(capMove));
    EXPECT_EQ(b.atRC(1, 1), kEmpty);
    EXPECT_EQ(b.koSq(), cellIndex(1, 1));
    // Immediate recapture by White at (1,1) is illegal due to Ko!
    EXPECT_FALSE(b.isLegal(cellIndex(1, 1)));

    // Undo restores captured stone and clears ko
    ASSERT_TRUE(b.undo());
    EXPECT_EQ(b.atRC(1, 1), kWhite);
    EXPECT_EQ(b.koSq(), -1);
}

TEST(GoBoardTest, TwoPassesEndGameWithKomi) {
    Board b(7.5f);
    ASSERT_TRUE(b.play(kPassAction));
    EXPECT_FALSE(b.isTerminal());
    ASSERT_TRUE(b.play(kPassAction));
    EXPECT_TRUE(b.isTerminal());
    // Empty board with komi 7.5 -> White wins
    EXPECT_EQ(b.result(), GameResult::WhiteWin);
}

TEST(GoBoardTest, RandomPlayoutTerminates) {
    Board b;
    std::mt19937_64 rng(42);
    while (!b.isTerminal()) {
        int a = chooseRandomMove(b, rng);
        ASSERT_GE(a, 0);
        ASSERT_TRUE(b.play(a));
    }
    EXPECT_TRUE(b.isTerminal());
}
