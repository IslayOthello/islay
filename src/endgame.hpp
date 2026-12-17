#ifndef ISLAY_ENDGAME_HPP
#define ISLAY_ENDGAME_HPP

#include <chrono>
#include <optional>
#include <span>
#include <stop_token>

#include "board.hpp"

namespace islay {

  inline constexpr int kEndgameMaxEmpties = 14;

  struct RootEndgameResult {
    Square best_move    = NOMOVE;
    int    score        = 0;
    bool   exact_margin = false;
    bool   interrupted  = false;
  };

  struct EndgameLimits {
    std::stop_token                       stop;
    std::chrono::steady_clock::time_point deadline = std::chrono::steady_clock::time_point::max();
  };

  [[nodiscard]] int solve_exact_wld(const Board &board, int empties) noexcept;

  [[nodiscard]] int solve_exact_margin(const Board &board, int empties) noexcept;

  [[nodiscard]] std::optional<int> solve_endgame(const Board &board, int empties, bool want_margin,
                                                 const EndgameLimits &limits) noexcept;

  [[nodiscard]] RootEndgameResult solve_root_endgame(const Board &board, int empties, bool want_margin,
                                                     std::span<const Square> priority_order = {},
                                                     const EndgameLimits    &limits         = {}) noexcept;

  void clear_endgame_tt() noexcept;

  [[nodiscard]] bool endgame_selftest();

} // namespace islay

#endif
