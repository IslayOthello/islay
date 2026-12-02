#ifndef ISLAY_ENDGAME_HPP
#define ISLAY_ENDGAME_HPP

#include <span>

#include "board.hpp"

namespace islay {

  inline constexpr int kEndgameMaxEmpties = 14;

  struct RootEndgameResult {
    Square best_move    = NOMOVE;
    int    score        = 0;
    bool   exact_margin = false;
  };

  // Exact Win/Loss/Draw solver for small endgames (empties <= kEndgameMaxEmpties).
  // Returns +1 for Win, 0 for Draw, -1 for Loss from the perspective of board's mover.
  // Assumes Othello rules (pass if mover has no legal moves; terminal if both pass or board full).
  [[nodiscard]] int solve_exact_wld(const Board &board, int empties) noexcept;

  // Exact final disc margin from the perspective of board's mover.
  [[nodiscard]] int solve_exact_margin(const Board &board, int empties) noexcept;

  // Direct root endgame solver returning the best legal move alongside the score.
  // When want_margin is true, solves for exact disc margin via PVS.
  // When want_margin is false, solves WLD (-1/0/+1) and stops on the first winning (+1)
  // move, following priority_order when provided.
  [[nodiscard]] RootEndgameResult solve_root_endgame(const Board &board, int empties, bool want_margin,
                                                     std::span<const Square> priority_order = {}) noexcept;

  // Clear the calling thread's endgame transposition table.
  void clear_endgame_tt() noexcept;

  // Standalone self-test comparing solve_exact_wld against an unpruned minimax reference.
  [[nodiscard]] bool endgame_selftest();

} // namespace islay

#endif // ISLAY_ENDGAME_HPP
