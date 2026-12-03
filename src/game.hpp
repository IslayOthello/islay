#ifndef ISLAY_GAME_HPP
#define ISLAY_GAME_HPP

#include "board.hpp"

namespace islay {

  inline constexpr int kPolicySize = 65;

  struct GameStatus {
    Bitboard moves{};
    bool     forced_pass{};
    int      value{};

    [[nodiscard]] bool terminal() const noexcept { return !moves && !forced_pass; }
    [[nodiscard]] int  action_count() const noexcept { return popcount(moves) + forced_pass; }
    [[nodiscard]] bool legal(Square action) const noexcept {
      return action == PASS ? forced_pass : action >= 0 && action < PASS && (moves & square_bb(action));
    }
  };

  [[nodiscard]] GameStatus game_status(const Board &board) noexcept;
  [[nodiscard]] bool       try_play(const Board &board, Square action, Board &next) noexcept;
  [[nodiscard]] Square     symmetry_action(Square action, int symmetry) noexcept;
  [[nodiscard]] bool       game_selftest();

} // namespace islay

#endif
