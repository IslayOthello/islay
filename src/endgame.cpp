#include "endgame.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "bitboard.hpp"
#include "game.hpp"
#include "hash.hpp"
#include "movegen.hpp"

namespace islay {
  namespace {

    struct alignas(16) EndgameTTEntry {
      std::uint64_t key       = 0;
      std::int8_t   lower     = -2;
      std::int8_t   upper     = 2;
      std::uint8_t  empties   = 0;
      std::uint8_t  best_move = NOMOVE;
    };

    // Per-thread 16 MiB transposition table = 1,048,576 slots of 16 bytes.
    // Endgame solving is used by concurrent self-play workers; a shared table
    // would introduce races or require a lock on every probe and store.
    constexpr std::size_t                    kEndgameTTSlots = 1048576;
    thread_local std::vector<EndgameTTEntry> g_endgame_tt(kEndgameTTSlots);

    struct alignas(16) EndgameMarginTTEntry {
      std::uint64_t key     = 0;
      std::int8_t   lower   = -65;
      std::int8_t   upper   = 65;
      std::uint8_t  empties = 0;
      std::uint8_t  pad[3]  = {};
    };

    thread_local std::vector<EndgameMarginTTEntry> g_endgame_margin_tt(kEndgameTTSlots);

    ISLAY_FORCEINLINE int solve1(const Board &b, Bitboard moves) noexcept {
      const int    p = popcount(b.player), o = popcount(b.opponent);
      const Square e = static_cast<Square>(lsb(~(b.player | b.opponent)));
      if (moves != 0) {
        const int f      = popcount(flip(e, b.player, b.opponent));
        const int margin = p - o + 1 + 2 * f;
        return (margin > 0) - (margin < 0);
      }
      const Bitboard of = flip(e, b.opponent, b.player);
      if (of != 0) {
        const int margin = p - o - 1 - 2 * popcount(of);
        return (margin > 0) - (margin < 0);
      }
      const int margin = p - o;
      return (margin > 0) - (margin < 0);
    }

    int solve_wld_impl(const Board &b, Bitboard moves, int alpha, int beta, int empties) noexcept;

    ISLAY_FORCEINLINE int solve2(const Board &b, Bitboard moves, int alpha, int beta) noexcept {
      if (!moves) {
        const Board    passed     = b.passed();
        const Bitboard pass_moves = passed.moves();
        if (pass_moves)
          return -solve2(passed, pass_moves, -beta, -alpha);
        const int margin = popcount(b.player) - popcount(b.opponent);
        return (margin > 0) - (margin < 0);
      }
      Bitboard m = moves;
      while (m) {
        const Square sq    = pop_lsb(m);
        const Board  nb    = b.play(sq);
        const int    score = -solve1(nb, nb.moves());
        if (score >= beta)
          return score;
        if (score > alpha)
          alpha = score;
      }
      return alpha;
    }

    int solve_wld_impl(const Board &b, Bitboard moves, int alpha, int beta, int empties) noexcept {
      if (empties == 1)
        return solve1(b, moves);
      if (empties == 2)
        return solve2(b, moves, alpha, beta);

      if (!moves) {
        const Board    passed     = b.passed();
        const Bitboard pass_moves = passed.moves();
        if (pass_moves)
          return -solve_wld_impl(passed, pass_moves, -beta, -alpha, empties);
        const int margin = popcount(b.player) - popcount(b.opponent);
        return (margin > 0) - (margin < 0);
      }

      // Single legal move: skip TT and ordering
      if (!(moves & (moves - 1))) {
        const Board nb = b.play(lsb(moves));
        return -solve_wld_impl(nb, nb.moves(), -beta, -alpha, empties - 1);
      }

      // Fast path for 3 empties: corners first, call solve2 directly
      if (empties == 3) {
        Bitboard m       = moves;
        Bitboard corners = m & kCorners;
        while (corners) {
          const Square sq    = pop_lsb(corners);
          const Board  nb    = b.play(sq);
          const int    score = -solve2(nb, nb.moves(), -beta, -alpha);
          if (score >= beta)
            return score;
          if (score > alpha)
            alpha = score;
        }
        m &= ~kCorners;
        while (m) {
          const Square sq    = pop_lsb(m);
          const Board  nb    = b.play(sq);
          const int    score = -solve2(nb, nb.moves(), -beta, -alpha);
          if (score >= beta)
            return score;
          if (score > alpha)
            alpha = score;
        }
        return alpha;
      }

      // Fast path for 4 empties: corners first, then odd-quadrant parity moves, skip TT
      if (empties == 4) {
        Bitboard m       = moves;
        Bitboard corners = m & kCorners;
        while (corners) {
          const Square sq    = pop_lsb(corners);
          const Board  nb    = b.play(sq);
          const int    score = -solve_wld_impl(nb, nb.moves(), -beta, -alpha, 3);
          if (score >= beta)
            return score;
          if (score > alpha)
            alpha = score;
        }
        m &= ~kCorners;
        if (m & (m - 1)) {
          const Bitboard empty_bb = ~(b.player | b.opponent);
          Bitboard       odd_q    = 0;
          for (int q = 0; q < 4; ++q) {
            if (popcount(empty_bb & kQuadrant[q]) & 1)
              odd_q |= kQuadrant[q];
          }
          Bitboard odd_moves = m & odd_q;
          if (odd_moves && odd_moves != m) {
            m &= ~odd_moves;
            while (odd_moves) {
              const Square sq    = pop_lsb(odd_moves);
              const Board  nb    = b.play(sq);
              const int    score = -solve_wld_impl(nb, nb.moves(), -beta, -alpha, 3);
              if (score >= beta)
                return score;
              if (score > alpha)
                alpha = score;
            }
          }
        }
        while (m) {
          const Square sq    = pop_lsb(m);
          const Board  nb    = b.play(sq);
          const int    score = -solve_wld_impl(nb, nb.moves(), -beta, -alpha, 3);
          if (score >= beta)
            return score;
          if (score > alpha)
            alpha = score;
        }
        return alpha;
      }

      // TT probe BEFORE searching corners so exact/cutoff entries return immediately
      const auto [canonical, sym] = b.canonical_symmetry();
      const std::uint64_t key     = hash_board(canonical.player, canonical.opponent);
      const std::size_t   idx     = key & (kEndgameTTSlots - 1);
      EndgameTTEntry     &entry   = g_endgame_tt[idx];

      Square tt_move = NOMOVE;
      if (entry.key == key && entry.empties == empties) {
        if (entry.lower >= beta)
          return entry.lower;
        if (entry.upper <= alpha)
          return entry.upper;
        alpha = std::max(alpha, static_cast<int>(entry.lower));
        beta  = std::min(beta, static_cast<int>(entry.upper));
        if (alpha >= beta)
          return alpha;
        if (entry.best_move < 64) {
          const int    inv_sym = (sym == 5 ? 6 : sym == 6 ? 5 : sym);
          const Square sq      = symmetry_action(entry.best_move, inv_sym);
          if (moves & square_bb(sq))
            tt_move = sq;
        }
      }

      const int orig_alpha = alpha;
      Square    best_sq    = NOMOVE;
      bool      searched   = false;
      Bitboard  m          = moves;

      auto store_fail_high = [&](int score, Square sq) noexcept {
        const auto canon_best = static_cast<std::uint8_t>(symmetry_action(sq, sym));
        if (entry.key != key || entry.empties != empties) {
          entry.key       = key;
          entry.empties   = static_cast<std::uint8_t>(empties);
          entry.lower     = static_cast<std::int8_t>(score);
          entry.upper     = 2;
          entry.best_move = canon_best;
        } else {
          entry.lower     = std::max(entry.lower, static_cast<std::int8_t>(score));
          entry.best_move = canon_best;
        }
      };

      auto search_child = [&](const Board &nb, Bitboard nb_moves) noexcept -> int {
        int score;
        if (!searched || alpha + 1 >= beta) {
          score = -solve_wld_impl(nb, nb_moves, -beta, -alpha, empties - 1);
        } else {
          score = -solve_wld_impl(nb, nb_moves, -alpha - 1, -alpha, empties - 1);
          if (score > alpha && score < beta)
            score = -solve_wld_impl(nb, nb_moves, -beta, -alpha, empties - 1);
        }
        searched = true;
        return score;
      };

      // 1. Try TT best move first
      if (tt_move != NOMOVE) {
        const Board nb    = b.play(tt_move);
        const int   score = search_child(nb, nb.moves());
        if (score >= beta) {
          store_fail_high(score, tt_move);
          return score;
        }
        if (score > alpha) {
          alpha   = score;
          best_sq = tt_move;
        }
        m &= ~square_bb(tt_move);
      }

      // 2. Corners next
      Bitboard corners = m & kCorners;
      if (corners) {
        Bitboard c = corners;
        while (c) {
          const Square sq    = pop_lsb(c);
          const Board  nb    = b.play(sq);
          const int    score = search_child(nb, nb.moves());
          if (score >= beta) {
            store_fail_high(score, sq);
            return score;
          }
          if (score > alpha) {
            alpha   = score;
            best_sq = sq;
          }
        }
        m &= ~kCorners;
      }

      if (m) {
        if (!(m & (m - 1))) {
          const Square sq    = lsb(m);
          const Board  nb    = b.play(sq);
          const int    score = search_child(nb, nb.moves());
          if (score >= beta) {
            store_fail_high(score, sq);
            return score;
          }
          if (score > alpha) {
            alpha   = score;
            best_sq = sq;
          }
        } else {
          // 3. Min-mobility heuristic with fast quadrant-parity tie-break (reuse nb and nb_moves)
          const Bitboard empty_bb = ~(b.player | b.opponent);
          Bitboard       odd_q    = 0;
          for (int q = 0; q < 4; ++q) {
            if (popcount(empty_bb & kQuadrant[q]) & 1)
              odd_q |= kQuadrant[q];
          }
          struct MoveScore {
            Square   sq;
            Board    nb;
            Bitboard nb_moves;
            int      order_key;
          };
          std::array<MoveScore, 32> candidates;
          int                       count = 0;
          Bitboard                  rem   = m;
          while (rem) {
            const Square   sq       = pop_lsb(rem);
            const Board    nb       = b.play(sq);
            const Bitboard nb_moves = nb.moves();
            if (!nb_moves) {
              const int score = search_child(nb, 0);
              if (score >= beta) {
                store_fail_high(score, sq);
                return score;
              }
              if (score > alpha) {
                alpha   = score;
                best_sq = sq;
              }
            } else {
              const int      opp_mob      = popcount(nb_moves);
              const Bitboard sq_bb        = square_bb(sq);
              const int      parity_bonus = (odd_q & sq_bb) ? 1 : 0;
              int            adj_penalty  = 0;
              if (kXSquares & sq_bb) {
                const Square c = (sq == 9 ? 0 : sq == 14 ? 7 : sq == 49 ? 56 : 63);
                if (square_bb(c) & empty_bb)
                  adj_penalty = 4;
              } else if (kCSquares & sq_bb) {
                const Square c = (sq == 1 || sq == 8 ? 0 : sq == 6 || sq == 15 ? 7 : sq == 48 || sq == 57 ? 56 : 63);
                if (square_bb(c) & empty_bb)
                  adj_penalty = 2;
              }
              candidates[count++] = {sq, nb, nb_moves, opp_mob * 4 - parity_bonus * 2 + adj_penalty};
            }
          }

          for (int i = 1; i < count; ++i) {
            MoveScore key_s = candidates[i];
            int       j     = i - 1;
            while (j >= 0 && candidates[j].order_key > key_s.order_key) {
              candidates[j + 1] = candidates[j];
              --j;
            }
            candidates[j + 1] = key_s;
          }

          for (int i = 0; i < count; ++i) {
            const auto &cand  = candidates[i];
            const int   score = search_child(cand.nb, cand.nb_moves);
            if (score >= beta) {
              store_fail_high(score, cand.sq);
              return score;
            }
            if (score > alpha) {
              alpha   = score;
              best_sq = cand.sq;
            }
          }
        }
      }

      if (entry.key != key || entry.empties != empties) {
        entry.key       = key;
        entry.empties   = static_cast<std::uint8_t>(empties);
        entry.lower     = -2;
        entry.upper     = 2;
        entry.best_move = NOMOVE;
      }
      if (best_sq != NOMOVE)
        entry.best_move = static_cast<std::uint8_t>(symmetry_action(best_sq, sym));
      if (alpha <= orig_alpha) {
        entry.upper = std::min(entry.upper, static_cast<std::int8_t>(alpha));
      } else {
        entry.lower = static_cast<std::int8_t>(alpha);
        entry.upper = static_cast<std::int8_t>(alpha);
      }
      return alpha;
    }

    int solve_margin(const Board &b, int alpha, int beta, int empties) noexcept;

    ISLAY_FORCEINLINE int solve_margin_1(const Board &b, Bitboard moves) noexcept {
      const int    p = popcount(b.player), o = popcount(b.opponent);
      const Square e = static_cast<Square>(lsb(~(b.player | b.opponent)));
      if (moves != 0) {
        const int f = popcount(flip(e, b.player, b.opponent));
        return p - o + 1 + 2 * f;
      }
      const Bitboard of = flip(e, b.opponent, b.player);
      if (of != 0)
        return p - o - 1 - 2 * popcount(of);
      return p - o;
    }

    ISLAY_FORCEINLINE int solve_margin_2(const Board &b, Bitboard moves, int alpha, int beta) noexcept {
      if (!moves) {
        const Board passed = b.passed();
        if (passed.has_moves())
          return -solve_margin(passed, -beta, -alpha, 2);
        return popcount(b.player) - popcount(b.opponent);
      }
      Bitboard m = moves;
      while (m) {
        const Square sq    = pop_lsb(m);
        const Board  nb    = b.play(sq);
        const int    score = -solve_margin_1(nb, nb.moves());
        if (score >= beta)
          return score;
        if (score > alpha)
          alpha = score;
      }
      return alpha;
    }

    int solve_margin(const Board &b, int alpha, int beta, int empties) noexcept {
      if (empties <= 0)
        return popcount(b.player) - popcount(b.opponent);
      if (empties == 1)
        return solve_margin_1(b, b.moves());
      if (empties == 2)
        return solve_margin_2(b, b.moves(), alpha, beta);

      const Bitboard moves = b.moves();
      if (!moves) {
        const Board passed = b.passed();
        if (passed.has_moves())
          return -solve_margin(passed, -beta, -alpha, empties);
        return popcount(b.player) - popcount(b.opponent);
      }

      // Corners first for quick cutoffs
      Bitboard m       = moves;
      Bitboard corners = m & kCorners;
      if (corners) {
        Bitboard c = corners;
        while (c) {
          const Square sq    = pop_lsb(c);
          const int    score = -solve_margin(b.play(sq), -beta, -alpha, empties - 1);
          if (score >= beta)
            return score;
          if (score > alpha)
            alpha = score;
        }
        m &= ~kCorners;
      }

      if (!m)
        return alpha;

      // Fast path for small empties or single remaining move (skip canonical/TT/sorting)
      if (empties <= 4 || !(m & (m - 1))) {
        while (m) {
          const Square sq    = pop_lsb(m);
          const int    score = -solve_margin(b.play(sq), -beta, -alpha, empties - 1);
          if (score >= beta)
            return score;
          if (score > alpha)
            alpha = score;
        }
        return alpha;
      }

      const Board           canonical = b.canonical();
      const std::uint64_t   key       = hash_board(canonical.player, canonical.opponent);
      const std::size_t     idx       = key & (kEndgameTTSlots - 1);
      EndgameMarginTTEntry &entry     = g_endgame_margin_tt[idx];

      if (entry.key == key && entry.empties == empties) {
        if (entry.lower >= beta)
          return entry.lower;
        if (entry.upper <= alpha)
          return entry.upper;
        alpha = std::max(alpha, static_cast<int>(entry.lower));
        beta  = std::min(beta, static_cast<int>(entry.upper));
        if (alpha >= beta)
          return alpha;
      }

      const int orig_alpha = alpha;

      struct MoveScore {
        Square sq;
        int    opp_mobility;
      };
      std::array<MoveScore, 32> candidates;
      int                       count = 0;
      Bitboard                  rem   = m;
      while (rem) {
        const Square sq      = pop_lsb(rem);
        const Board  nb      = b.play(sq);
        const int    opp_mob = popcount(nb.moves());
        if (opp_mob == 0) {
          const int score = -solve_margin(nb, -beta, -alpha, empties - 1);
          if (score >= beta) {
            if (entry.key != key || entry.empties != empties) {
              entry.key     = key;
              entry.empties = static_cast<std::uint8_t>(empties);
              entry.lower   = static_cast<std::int8_t>(score);
              entry.upper   = 65;
            } else {
              entry.lower = std::max(entry.lower, static_cast<std::int8_t>(score));
            }
            return score;
          }
          if (score > alpha)
            alpha = score;
        } else {
          candidates[count++] = {sq, opp_mob};
        }
      }

      for (int i = 1; i < count; ++i) {
        MoveScore key_s = candidates[i];
        int       j     = i - 1;
        while (j >= 0 && candidates[j].opp_mobility > key_s.opp_mobility) {
          candidates[j + 1] = candidates[j];
          --j;
        }
        candidates[j + 1] = key_s;
      }

      for (int i = 0; i < count; ++i) {
        const int score = -solve_margin(b.play(candidates[i].sq), -beta, -alpha, empties - 1);
        if (score >= beta) {
          if (entry.key != key || entry.empties != empties) {
            entry.key     = key;
            entry.empties = static_cast<std::uint8_t>(empties);
            entry.lower   = static_cast<std::int8_t>(score);
            entry.upper   = 65;
          } else {
            entry.lower = std::max(entry.lower, static_cast<std::int8_t>(score));
          }
          return score;
        }
        if (score > alpha)
          alpha = score;
      }

      if (entry.key != key || entry.empties != empties) {
        entry.key     = key;
        entry.empties = static_cast<std::uint8_t>(empties);
        entry.lower   = -65;
        entry.upper   = 65;
      }
      if (alpha <= orig_alpha)
        entry.upper = std::min(entry.upper, static_cast<std::int8_t>(alpha));
      else {
        entry.lower = static_cast<std::int8_t>(alpha);
        entry.upper = static_cast<std::int8_t>(alpha);
      }
      return alpha;
    }

    // Unpruned minimax reference oracle used solely for self-testing.
    int reference_exact_outcome(const Board &board) {
      auto moves = board.moves();
      if (!moves) {
        if (board.passed().has_moves())
          return -reference_exact_outcome(board.passed());
        const int margin = popcount(board.player) - popcount(board.opponent);
        return (margin > 0) - (margin < 0);
      }
      int best = -1;
      while (moves)
        best = std::max(best, -reference_exact_outcome(board.play(pop_lsb(moves))));
      return best;
    }

    int reference_exact_margin(const Board &board) {
      auto moves = board.moves();
      if (!moves) {
        if (board.passed().has_moves())
          return -reference_exact_margin(board.passed());
        return popcount(board.player) - popcount(board.opponent);
      }
      int best = -65;
      while (moves)
        best = std::max(best, -reference_exact_margin(board.play(pop_lsb(moves))));
      return best;
    }

  } // namespace

  void clear_endgame_tt() noexcept {
    for (auto &e: g_endgame_tt) {
      e.key       = 0;
      e.lower     = -2;
      e.upper     = 2;
      e.empties   = 0;
      e.best_move = NOMOVE;
    }
    for (auto &e: g_endgame_margin_tt) {
      e.key     = 0;
      e.lower   = -65;
      e.upper   = 65;
      e.empties = 0;
    }
  }

  int solve_exact_wld(const Board &board, int empties) noexcept {
    if (empties <= 0) {
      const int margin = popcount(board.player) - popcount(board.opponent);
      return (margin > 0) - (margin < 0);
    }
    return solve_wld_impl(board, board.moves(), -1, 1, empties);
  }

  int solve_exact_margin(const Board &board, int empties) noexcept { return solve_margin(board, -65, 65, empties); }

  bool endgame_selftest() {
    clear_endgame_tt();
    // 1. Edge case: full board
    const Board full{0x5555555555555555ULL, 0xAAAAAAAAAAAAAAAAULL};
    if (solve_exact_wld(full, 0) != 0)
      return false;

    // 2. Play out deterministic pseudo-random games to 1..7 empties and verify against reference
    std::uint64_t rng     = 20260910;
    int           checked = 0, wins = 0, draws = 0, losses = 0;

    for (int trial = 0; trial < 200; ++trial) {
      Board b = Board::start();
      rng ^= rng << 13;
      rng ^= rng >> 7;
      rng ^= rng << 17;
      const int target_empties = 1 + static_cast<int>(rng % 7); // 1..7

      while (64 - b.count() > target_empties) {
        Bitboard moves = b.moves();
        if (!moves) {
          if (!b.passed().has_moves())
            break;
          b = b.passed();
          continue;
        }
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        int    count = popcount(moves);
        int    pick  = static_cast<int>(rng % static_cast<std::uint64_t>(count));
        Square sq    = 0;
        for (int i = 0; i <= pick; ++i)
          sq = pop_lsb(moves);
        b = b.play(sq);
      }

      const int empties = 64 - b.count();
      if (empties <= kEndgameMaxEmpties) {
        const int actual   = solve_exact_wld(b, empties);
        const int expected = reference_exact_outcome(b);
        if (actual != expected)
          return false;
        if (solve_exact_margin(b, empties) != reference_exact_margin(b))
          return false;
        ++checked;
        wins += (actual == 1);
        draws += (actual == 0);
        losses += (actual == -1);
      }
    }

    // Ensure we covered all 3 outcomes across diverse positions
    if (checked < 100 || !wins || !draws || !losses)
      return false;

    return true;
  }

} // namespace islay
