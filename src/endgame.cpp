#include "endgame.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include "bitboard.hpp"
#include "game.hpp"
#include "hash.hpp"
#include "movegen.hpp"

namespace islay {
  namespace {

    template<std::int8_t kLowerInit, std::int8_t kUpperInit>
    struct alignas(16) EndgameTTEntry {
      std::uint64_t key       = 0;
      std::int8_t   lower     = kLowerInit;
      std::int8_t   upper     = kUpperInit;
      std::uint8_t  empties   = 0;
      std::uint8_t  best_move = NOMOVE;
    };

    template<typename Entry>
    struct alignas(32) EndgameTTBucket {
      Entry deep{};
      Entry recent{};
    };

    constexpr std::size_t kEndgameTTBuckets = 524288;

    using WldTTEntry     = EndgameTTEntry<-2, 2>;
    using MarginTTEntry  = EndgameTTEntry<-65, 65>;
    using WldTTBucket    = EndgameTTBucket<WldTTEntry>;
    using MarginTTBucket = EndgameTTBucket<MarginTTEntry>;

    thread_local std::vector<WldTTBucket>    g_endgame_tt(kEndgameTTBuckets);
    thread_local std::vector<MarginTTBucket> g_endgame_margin_tt(kEndgameTTBuckets);

    template<bool IsMargin>
    [[nodiscard]] auto &endgame_tt_for() noexcept {
      if constexpr (IsMargin)
        return g_endgame_margin_tt;
      else
        return g_endgame_tt;
    }

    template<bool IsMargin>
    [[nodiscard]] ISLAY_FORCEINLINE int terminal_value(const Board &b) noexcept {
      const int margin = popcount(b.player) - popcount(b.opponent);
      if constexpr (IsMargin)
        return margin;
      else
        return (margin > 0) - (margin < 0);
    }

    template<bool IsMargin>
    [[nodiscard]] ISLAY_FORCEINLINE int sentinel_low() noexcept {
      return IsMargin ? -65 : -2;
    }

    [[nodiscard]] ISLAY_FORCEINLINE Bitboard full_ranks(Bitboard occ) noexcept {
      Bitboard fh = occ & (occ >> 4);
      fh &= (fh >> 2);
      fh &= (fh >> 1);
      return (fh & kFileA) * 0xFFULL;
    }

    [[nodiscard]] ISLAY_FORCEINLINE Bitboard full_files(Bitboard occ) noexcept {
      Bitboard fv = occ & (occ >> 32);
      fv &= (fv >> 16);
      fv &= (fv >> 8);
      return (fv & kRank1) * 0x0101010101010101ULL;
    }

    [[nodiscard]] ISLAY_FORCEINLINE Bitboard full_diag7(Bitboard occ) noexcept {
      const Bitboard e  = ~occ;
      Bitboard       ep = e | ((e & ~kFileA) << 7);
      ep |= (ep & 0xFCFCFCFCFCFCFCFCULL) << 14;
      ep |= (ep & 0xF0F0F0F0F0F0F0F0ULL) << 28;
      Bitboard em = e | ((e & ~kFileH) >> 7);
      em |= (em & 0x3F3F3F3F3F3F3F3FULL) >> 14;
      em |= (em & 0x0F0F0F0F0F0F0F0FULL) >> 28;
      return occ & ~(ep | em);
    }

    [[nodiscard]] ISLAY_FORCEINLINE Bitboard full_diag9(Bitboard occ) noexcept {
      const Bitboard e  = ~occ;
      Bitboard       ep = e | ((e & ~kFileH) << 9);
      ep |= (ep & 0x3F3F3F3F3F3F3F3FULL) << 18;
      ep |= (ep & 0x0F0F0F0F0F0F0F0FULL) << 36;
      Bitboard em = e | ((e & ~kFileA) >> 9);
      em |= (em & 0xFCFCFCFCFCFCFCFCULL) >> 18;
      em |= (em & 0xF0F0F0F0F0F0F0F0ULL) >> 36;
      return occ & ~(ep | em);
    }

    [[nodiscard]] Bitboard exact_stable_discs(Bitboard p, Bitboard occ) noexcept {
      const Bitboard fh     = full_ranks(occ) | kFileA | kFileH;
      const Bitboard fv     = full_files(occ) | kRank1 | kRank8;
      const Bitboard fd7    = full_diag7(occ) | kEdges;
      const Bitboard fd9    = full_diag9(occ) | kEdges;
      Bitboard       stable = p & fh & fv & fd7 & fd9;
      if (!stable)
        return 0;
      for (;;) {
        const Bitboard sh   = fh | ((stable << 1) & ~kFileA) | ((stable >> 1) & ~kFileH);
        const Bitboard sv   = fv | (stable << 8) | (stable >> 8);
        const Bitboard sd7  = fd7 | ((stable << 7) & ~kFileH) | ((stable >> 7) & ~kFileA);
        const Bitboard sd9  = fd9 | ((stable << 9) & ~kFileA) | ((stable >> 9) & ~kFileH);
        const Bitboard next = p & sh & sv & sd7 & sd9;
        if (next == stable)
          return stable;
        stable = next;
      }
    }

    [[nodiscard]] ISLAY_FORCEINLINE Bitboard fast_odd_quadrants(Bitboard empty_bb) noexcept {
      Bitboard q = empty_bb ^ (empty_bb >> 2);
      q ^= q >> 1;
      q ^= q >> 16;
      q ^= q >> 8;
      const Bitboard lo = ((q & 1ULL) * 0x0F0F0F0FULL) | (((q >> 4) & 1ULL) * 0xF0F0F0F0ULL);
      const Bitboard hi = (((q >> 32) & 1ULL) * 0x0F0F0F0FULL) | (((q >> 36) & 1ULL) * 0xF0F0F0F0ULL);
      return lo | (hi << 32);
    }

    template<bool IsMargin>
    ISLAY_FORCEINLINE int solve1_at(const Board &b, Square e) noexcept {
      const int      p  = popcount(b.player);
      const Bitboard pf = flip(e, b.player, b.opponent);
      if (pf != 0) {
        const int total = p + popcount(pf);
        if constexpr (IsMargin)
          return 2 * total - 62;
        else
          return (total > 31) - (total < 31);
      }
      const Bitboard of = flip(e, b.opponent, b.player);
      if (of != 0) {
        const int total = p - popcount(of);
        if constexpr (IsMargin)
          return 2 * total - 64;
        else
          return (total > 32) - (total < 32);
      }
      if constexpr (IsMargin)
        return 2 * p - 63;
      else
        return (p >= 32) ? 1 : -1;
    }

    template<bool IsMargin>
    ISLAY_FORCEINLINE int solve2_at(const Board &b, Square s0, Square s1, int alpha, int beta) noexcept {
      const Bitboard f0 = flip(s0, b.player, b.opponent);
      if (f0 != 0) {
        const Board nb0{b.opponent ^ f0, b.player ^ (f0 | square_bb(s0))};
        const int   sc0 = -solve1_at<IsMargin>(nb0, s1);
        if (sc0 >= beta)
          return sc0;
        if (sc0 > alpha)
          alpha = sc0;
        const Bitboard f1 = flip(s1, b.player, b.opponent);
        if (f1 != 0) {
          const Board nb1{b.opponent ^ f1, b.player ^ (f1 | square_bb(s1))};
          const int   sc1 = -solve1_at<IsMargin>(nb1, s0);
          if (sc1 > alpha)
            return sc1;
        }
        return alpha;
      }
      const Bitboard f1 = flip(s1, b.player, b.opponent);
      if (f1 != 0) {
        const Board nb1{b.opponent ^ f1, b.player ^ (f1 | square_bb(s1))};
        return -solve1_at<IsMargin>(nb1, s0);
      }

      const Board    passed = b.passed();
      const Bitboard of0    = flip(s0, passed.player, passed.opponent);
      const Bitboard of1    = flip(s1, passed.player, passed.opponent);
      if ((of0 | of1) == 0)
        return terminal_value<IsMargin>(b);

      int       oa = -beta;
      const int ob = -alpha;
      if (of0 != 0) {
        const Board nb0{passed.opponent ^ of0, passed.player ^ (of0 | square_bb(s0))};
        const int   sc0 = -solve1_at<IsMargin>(nb0, s1);
        if (sc0 >= ob)
          return -sc0;
        if (sc0 > oa)
          oa = sc0;
      }
      if (of1 != 0) {
        const Board nb1{passed.opponent ^ of1, passed.player ^ (of1 | square_bb(s1))};
        const int   sc1 = -solve1_at<IsMargin>(nb1, s0);
        if (sc1 > oa)
          oa = sc1;
      }
      return -oa;
    }

    template<bool IsMargin>
    int solve3_at(const Board &b, Square s0, Square s1, Square s2, int alpha, int beta) noexcept {
      int            best = sentinel_low<IsMargin>();
      const Bitboard f0   = flip(s0, b.player, b.opponent);
      if (f0 != 0) {
        const Board nb0{b.opponent ^ f0, b.player ^ (f0 | square_bb(s0))};
        best = -solve2_at<IsMargin>(nb0, s1, s2, -beta, -alpha);
        if (best >= beta)
          return best;
        if (best > alpha)
          alpha = best;
      }
      const Bitboard f1 = flip(s1, b.player, b.opponent);
      if (f1 != 0) {
        const Board nb1{b.opponent ^ f1, b.player ^ (f1 | square_bb(s1))};
        const int   sc = -solve2_at<IsMargin>(nb1, s0, s2, -beta, -alpha);
        if (sc >= beta)
          return sc;
        if (sc > best)
          best = sc;
        if (sc > alpha)
          alpha = sc;
      }
      const Bitboard f2 = flip(s2, b.player, b.opponent);
      if (f2 != 0) {
        const Board nb2{b.opponent ^ f2, b.player ^ (f2 | square_bb(s2))};
        const int   sc = -solve2_at<IsMargin>(nb2, s0, s1, -beta, -alpha);
        if (sc > best)
          best = sc;
        return best > alpha ? best : alpha;
      }
      if (best > sentinel_low<IsMargin>())
        return alpha;

      const Board    passed = b.passed();
      const Bitboard of0    = flip(s0, passed.player, passed.opponent);
      const Bitboard of1    = flip(s1, passed.player, passed.opponent);
      const Bitboard of2    = flip(s2, passed.player, passed.opponent);
      if ((of0 | of1 | of2) == 0)
        return terminal_value<IsMargin>(b);

      int       oa = -beta;
      const int ob = -alpha;
      if (of0 != 0) {
        const Board nb0{passed.opponent ^ of0, passed.player ^ (of0 | square_bb(s0))};
        const int   sc = -solve2_at<IsMargin>(nb0, s1, s2, -ob, -oa);
        if (sc >= ob)
          return -sc;
        if (sc > oa)
          oa = sc;
      }
      if (of1 != 0) {
        const Board nb1{passed.opponent ^ of1, passed.player ^ (of1 | square_bb(s1))};
        const int   sc = -solve2_at<IsMargin>(nb1, s0, s2, -ob, -oa);
        if (sc >= ob)
          return -sc;
        if (sc > oa)
          oa = sc;
      }
      if (of2 != 0) {
        const Board nb2{passed.opponent ^ of2, passed.player ^ (of2 | square_bb(s2))};
        const int   sc = -solve2_at<IsMargin>(nb2, s0, s1, -ob, -oa);
        if (sc >= ob)
          return -sc;
        if (sc > oa)
          oa = sc;
      }
      return -oa;
    }

    template<bool IsMargin>
    ISLAY_FORCEINLINE int solve3_fast(const Board &b, int alpha, int beta) noexcept {
      Bitboard rem = ~(b.player | b.opponent);
      Square   s0  = pop_lsb(rem);
      Square   s1  = pop_lsb(rem);
      Square   s2  = static_cast<Square>(lsb(rem));
      if (square_bb(s2) & kCorners)
        std::swap(s0, s2);
      if (square_bb(s1) & kCorners)
        std::swap(s0, s1);
      return solve3_at<IsMargin>(b, s0, s1, s2, alpha, beta);
    }

    template<bool IsMargin>
    int solve4_fast(const Board &b, Bitboard moves, int alpha, int beta) noexcept {
      if (!moves) {
        const Board    passed     = b.passed();
        const Bitboard pass_moves = passed.moves();
        if (pass_moves)
          return -solve4_fast<IsMargin>(passed, pass_moves, -beta, -alpha);
        return terminal_value<IsMargin>(b);
      }

      const Bitboard empty_bb   = ~(b.player | b.opponent);
      auto           eval_child = [&](Square sq) noexcept -> int {
        Bitboard rem = empty_bb ^ square_bb(sq);
        Square   s0  = pop_lsb(rem);
        Square   s1  = pop_lsb(rem);
        Square   s2  = static_cast<Square>(lsb(rem));
        if (square_bb(s2) & kCorners)
          std::swap(s0, s2);
        if (square_bb(s1) & kCorners)
          std::swap(s0, s1);
        return -solve3_at<IsMargin>(b.play(sq), s0, s1, s2, -beta, -alpha);
      };

      if (!(moves & (moves - 1)))
        return eval_child(static_cast<Square>(lsb(moves)));

      Bitboard m       = moves;
      Bitboard corners = m & kCorners;
      while (corners) {
        const int score = eval_child(pop_lsb(corners));
        if (score >= beta)
          return score;
        if (score > alpha)
          alpha = score;
      }
      m &= ~kCorners;
      if (m & (m - 1)) {
        const Bitboard odd_q     = fast_odd_quadrants(empty_bb);
        Bitboard       odd_moves = m & odd_q;
        if (odd_moves && odd_moves != m) {
          m &= ~odd_moves;
          while (odd_moves) {
            const int score = eval_child(pop_lsb(odd_moves));
            if (score >= beta)
              return score;
            if (score > alpha)
              alpha = score;
          }
        }
      }
      while (m) {
        const int score = eval_child(pop_lsb(m));
        if (score >= beta)
          return score;
        if (score > alpha)
          alpha = score;
      }
      return alpha;
    }

    struct EndgameInterrupted {};

    struct EndgameControl {
      static constexpr unsigned kPollInterval = 32;

      const EndgameLimits &limits;
      unsigned             nodes = 0;

      bool active() const noexcept {
        return limits.stop.stop_possible() || limits.deadline != std::chrono::steady_clock::time_point::max();
      }

      // Unwind before a partial score can update an ancestor's transposition entry.
      void poll() {
        if (nodes++ % kPollInterval == 0 &&
            (limits.stop.stop_requested() || (limits.deadline != std::chrono::steady_clock::time_point::max() &&
                                              std::chrono::steady_clock::now() >= limits.deadline)))
          throw EndgameInterrupted{};
      }
    };

    template<bool IsMargin>
    int solve_exact_impl(const Board &b, Bitboard moves, int alpha, int beta, int empties,
                         EndgameControl *control = nullptr) {
      if (control)
        control->poll();
      if (empties <= 0)
        return terminal_value<IsMargin>(b);
      if (empties == 1)
        return solve1_at<IsMargin>(b, static_cast<Square>(lsb(~(b.player | b.opponent))));
      if (empties == 2) {
        const Bitboard empty = ~(b.player | b.opponent);
        const Square   s0    = static_cast<Square>(lsb(empty));
        const Square   s1    = static_cast<Square>(lsb(empty ^ square_bb(s0)));
        return solve2_at<IsMargin>(b, s0, s1, alpha, beta);
      }
      if (empties == 3)
        return solve3_fast<IsMargin>(b, alpha, beta);
      if (empties == 4)
        return solve4_fast<IsMargin>(b, moves, alpha, beta);

      const int p_cnt = popcount(b.player);
      const int o_cnt = popcount(b.opponent);
      if (p_cnt == 0)
        return IsMargin ? -o_cnt : -1;
      if (o_cnt == 0)
        return IsMargin ? p_cnt : 1;

      if (!moves) {
        const Board    passed     = b.passed();
        const Bitboard pass_moves = passed.moves();
        if (pass_moves)
          return -solve_exact_impl<IsMargin>(passed, pass_moves, -beta, -alpha, empties, control);
        return terminal_value<IsMargin>(b);
      }

      if (!(moves & (moves - 1))) {
        const Board nb = b.play(static_cast<Square>(lsb(moves)));
        if (empties == 5)
          return -solve4_fast<IsMargin>(nb, nb.moves(), -beta, -alpha);
        return -solve_exact_impl<IsMargin>(nb, nb.moves(), -beta, -alpha, empties - 1, control);
      }

      constexpr int kStabilityMinEmpties = 8;
      constexpr int kTtMinEmpties        = 7;

      if (empties >= kStabilityMinEmpties) {
        const Bitboard occ = b.player | b.opponent;
        if constexpr (IsMargin) {
          if (b.opponent & kCorners) {
            const int max_margin = 64 - 2 * popcount(exact_stable_discs(b.opponent, occ));
            if (max_margin <= alpha)
              return max_margin;
            if (max_margin < beta)
              beta = max_margin;
          }
          if (b.player & kCorners) {
            const int min_margin = 2 * popcount(exact_stable_discs(b.player, occ)) - 64;
            if (min_margin >= beta)
              return min_margin;
            if (min_margin > alpha)
              alpha = min_margin;
          }
        } else {
          if (o_cnt >= 32 && (b.opponent & kCorners)) {
            const int s_opp = popcount(exact_stable_discs(b.opponent, occ));
            if (s_opp >= 33)
              return -1;
            if (s_opp == 32 && alpha >= 0)
              return 0;
          }
          if (p_cnt >= 32 && (b.player & kCorners)) {
            const int s_pla = popcount(exact_stable_discs(b.player, occ));
            if (s_pla >= 33)
              return 1;
            if (s_pla == 32 && beta <= 0)
              return 0;
          }
        }
      }

      const bool          use_tt  = (empties >= kTtMinEmpties);
      auto               &tt      = endgame_tt_for<IsMargin>();
      const std::uint64_t key     = use_tt ? hash_board(b.player, b.opponent) : 0;
      auto               &bucket  = tt[key & (kEndgameTTBuckets - 1)];
      Square              tt_move = NOMOVE;
      if (use_tt) {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(&bucket, 0, 1);
#endif
        for (const auto *slot: {&bucket.deep, &bucket.recent}) {
          if (slot->key == key && slot->empties == empties) {
            if (slot->lower >= beta)
              return slot->lower;
            if (slot->upper <= alpha)
              return slot->upper;
            alpha = std::max(alpha, static_cast<int>(slot->lower));
            beta  = std::min(beta, static_cast<int>(slot->upper));
            if (alpha >= beta)
              return alpha;
            if (slot->best_move < 64 && (moves & square_bb(slot->best_move)))
              tt_move = slot->best_move;
            break;
          }
        }
      }

      const int orig_alpha = alpha;
      Square    best_sq    = NOMOVE;
      bool      searched   = false;
      Bitboard  m          = moves;

      auto find_or_alloc_slot = [&]() noexcept -> auto & {
        if (bucket.deep.key == key && bucket.deep.empties == empties)
          return bucket.deep;
        if (bucket.recent.key == key && bucket.recent.empties == empties)
          return bucket.recent;
        if (empties >= bucket.deep.empties) {
          bucket.recent       = bucket.deep;
          bucket.deep         = {};
          bucket.deep.key     = key;
          bucket.deep.empties = static_cast<std::uint8_t>(empties);
          return bucket.deep;
        }
        bucket.recent         = {};
        bucket.recent.key     = key;
        bucket.recent.empties = static_cast<std::uint8_t>(empties);
        return bucket.recent;
      };

      auto store_fail_high = [&](int score, Square sq) noexcept {
        if (!use_tt)
          return;
        auto &slot     = find_or_alloc_slot();
        slot.lower     = std::max(slot.lower, static_cast<std::int8_t>(score));
        slot.best_move = static_cast<std::uint8_t>(sq);
      };

      auto search_child = [&](const Board &nb, Bitboard nb_moves) -> int {
        int score;
        if (!searched || alpha + 1 >= beta) {
          score = -solve_exact_impl<IsMargin>(nb, nb_moves, -beta, -alpha, empties - 1, control);
        } else {
          score = -solve_exact_impl<IsMargin>(nb, nb_moves, -alpha - 1, -alpha, empties - 1, control);
          if (score > alpha && score < beta)
            score = -solve_exact_impl<IsMargin>(nb, nb_moves, -beta, -alpha, empties - 1, control);
        }
        searched = true;
        return score;
      };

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

      if (m) {
        if (!(m & (m - 1))) {
          const Square sq    = static_cast<Square>(lsb(m));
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
          const Bitboard empty_bb = ~(b.player | b.opponent);
          const Bitboard odd_q    = fast_odd_quadrants(empty_bb);
          const Bitboard emp_nbrs = empties >= 9 ? dilate8(empty_bb) : 0;

          struct Candidate {
            Square   sq;
            Board    nb;
            Bitboard nb_moves;
            int      order_key;
          };
          std::array<Candidate, 32> candidates;
          int                       count = 0;
          Bitboard                  rem   = m;

          while (rem) {
            const Square sq = pop_lsb(rem);
            const Board  nb = b.play(sq);

            if (empties >= 8) {
              const std::uint64_t child_key = hash_board(nb.player, nb.opponent);
              const auto         &cb        = tt[child_key & (kEndgameTTBuckets - 1)];
              bool                skip      = false;
              for (const auto *slot: {&cb.deep, &cb.recent}) {
                if (slot->key == child_key && slot->empties == empties - 1) {
                  if (slot->upper <= -beta) {
                    const int score = -slot->upper;
                    store_fail_high(score, sq);
                    return score;
                  }
                  if (slot->lower >= -alpha)
                    skip = true;
                  break;
                }
              }
              if (skip)
                continue;
            }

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
              const Bitboard sbb          = square_bb(sq);
              const int      parity_bonus = (odd_q & sbb) ? 6 : 0;
              const int      edge_bonus   = (kEdges & sbb) ? 2 : 0;
              const int      opp_corner   = (nb_moves & kCorners) ? 4 : 0;
              int            adj_penalty  = 0;
              if (kXSquares & sbb) {
                const Square c = (sq == 9 ? 0 : sq == 14 ? 7 : sq == 49 ? 56 : 63);
                if (square_bb(c) & empty_bb)
                  adj_penalty = 8;
              } else if (kCSquares & sbb) {
                const Square c = (sq == 1 || sq == 8 ? 0 : sq == 6 || sq == 15 ? 7 : sq == 48 || sq == 57 ? 56 : 63);
                if (square_bb(c) & empty_bb)
                  adj_penalty = 4;
              }
              int frontier_key = 0;
              if (emp_nbrs) {
                const Bitboard fmask = emp_nbrs & ~sbb;
                frontier_key         = (popcount(fmask & nb.opponent) - popcount(fmask & nb.player)) * 2;
              }
              candidates[count++] = {sq, nb, nb_moves,
                                     opp_mob * 16 - parity_bonus - edge_bonus + opp_corner + adj_penalty +
                                             frontier_key};
            }
          }

          for (int i = 0; i < count; ++i) {
            int best_idx = i;
            for (int j = i + 1; j < count; ++j) {
              if (candidates[j].order_key < candidates[best_idx].order_key)
                best_idx = j;
            }
            if (best_idx != i)
              std::swap(candidates[i], candidates[best_idx]);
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

      if (use_tt) {
        auto &slot = find_or_alloc_slot();
        if (best_sq != NOMOVE)
          slot.best_move = static_cast<std::uint8_t>(best_sq);
        if (alpha <= orig_alpha) {
          slot.upper = std::min(slot.upper, static_cast<std::int8_t>(alpha));
        } else {
          slot.lower = static_cast<std::int8_t>(alpha);
          slot.upper = static_cast<std::int8_t>(alpha);
        }
      }
      return alpha;
    }

    int reference_exact_outcome(const Board &board) {
      auto moves = board.moves();
      if (!moves) {
        if (board.passed().has_moves())
          return -reference_exact_outcome(board.passed());
        return terminal_value<false>(board);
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
        return terminal_value<true>(board);
      }
      int best = -65;
      while (moves)
        best = std::max(best, -reference_exact_margin(board.play(pop_lsb(moves))));
      return best;
    }

    bool verify_stability_soundness(const Board &b, Bitboard s_pla, Bitboard s_opp, std::uint64_t &rng) {
      for (int playout = 0; playout < 16; ++playout) {
        Board cur      = b;
        bool  our_turn = true;
        int   pass_cnt = 0;
        while (pass_cnt < 2) {
          Bitboard m = cur.moves();
          if (!m) {
            cur      = cur.passed();
            our_turn = !our_turn;
            ++pass_cnt;
            continue;
          }
          pass_cnt = 0;
          rng ^= rng << 13;
          rng ^= rng >> 7;
          rng ^= rng << 17;
          const int cnt = popcount(m);
          int       k   = static_cast<int>(rng % static_cast<std::uint64_t>(cnt));
          Square    sq  = 0;
          for (int i = 0; i <= k; ++i)
            sq = pop_lsb(m);
          cur                    = cur.play(sq);
          our_turn               = !our_turn;
          const Bitboard now_pla = our_turn ? cur.player : cur.opponent;
          const Bitboard now_opp = our_turn ? cur.opponent : cur.player;
          if ((now_pla & s_pla) != s_pla || (now_opp & s_opp) != s_opp)
            return false;
        }
      }
      return true;
    }

    template<bool IsMargin>
    RootEndgameResult solve_root_impl(const Board &b, Bitboard moves, int empties,
                                      std::span<const Square> priority_order, EndgameControl *control,
                                      Square &best_sq) {
      if (empties <= 0)
        return {NOMOVE, terminal_value<IsMargin>(b), IsMargin};
      if (!moves) {
        if (b.passed().has_moves()) {
          best_sq = PASS;
          return {PASS, solve_exact_impl<IsMargin>(b, 0, IsMargin ? -65 : -1, IsMargin ? 65 : 1, empties, control),
                  IsMargin};
        }
        return {NOMOVE, terminal_value<IsMargin>(b), IsMargin};
      }
      if (!(moves & (moves - 1))) {
        best_sq        = static_cast<Square>(lsb(moves));
        const Board nb = b.play(best_sq);
        const int sc = -solve_exact_impl<IsMargin>(nb, nb.moves(), IsMargin ? -65 : -1, IsMargin ? 65 : 1, empties - 1,
                                                   control);
        return {best_sq, sc, IsMargin};
      }

      struct RootCand {
        Square   sq;
        Board    nb;
        Bitboard nb_moves;
        int      order_key;
      };
      std::array<RootCand, 32> cands;
      int                      cnt = 0;

      if (!priority_order.empty()) {
        Bitboard rem = moves;
        for (const Square sq: priority_order) {
          if (sq < 64 && (rem & square_bb(sq))) {
            rem &= ~square_bb(sq);
            const Board nb = b.play(sq);
            cands[cnt++]   = {sq, nb, nb.moves(), cnt};
          }
        }
        while (rem) {
          const Square sq = pop_lsb(rem);
          const Board  nb = b.play(sq);
          cands[cnt++]    = {sq, nb, nb.moves(), cnt};
        }
      } else {
        const Bitboard empty_bb = ~(b.player | b.opponent);
        const Bitboard odd_q    = fast_odd_quadrants(empty_bb);
        Bitboard       rem      = moves;
        while (rem) {
          const Square   sq  = pop_lsb(rem);
          const Board    nb  = b.play(sq);
          const Bitboard nbm = nb.moves();
          const Bitboard sbb = square_bb(sq);
          const int      key = nbm ? (popcount(nbm) * 16 - ((odd_q & sbb) ? 6 : 0) - ((kEdges & sbb) ? 2 : 0) +
                                      ((nbm & kCorners) ? 4 : 0))
                                   : -100;
          cands[cnt++]       = {sq, nb, nbm, key};
        }
        std::sort(cands.begin(), cands.begin() + cnt,
                  [](const RootCand &a, const RootCand &c) { return a.order_key < c.order_key; });
      }

      int    alpha      = IsMargin ? -65 : -1;
      int    beta       = IsMargin ? 65 : 1;
      int    best_score = IsMargin ? -65 : -2;
      best_sq           = cands[0].sq;
      if constexpr (IsMargin) {
        if (empties >= 8) {
          const int wld = solve_exact_impl<false>(b, moves, -1, 1, empties, control);
          if (wld == 0) {
            for (int i = 0; i < cnt; ++i) {
              const int sc = -solve_exact_impl<false>(cands[i].nb, cands[i].nb_moves, -1, 0, empties - 1, control);
              if (sc >= 0)
                return {cands[i].sq, 0, true};
            }
          } else if (wld > 0) {
            alpha      = 0;
            best_score = 0;
          } else {
            beta = 0;
          }
        }
      }
      for (int i = 0; i < cnt; ++i) {
        int sc;
        if (i == 0 || alpha + 1 >= beta) {
          sc = -solve_exact_impl<IsMargin>(cands[i].nb, cands[i].nb_moves, -beta, -alpha, empties - 1, control);
        } else {
          sc = -solve_exact_impl<IsMargin>(cands[i].nb, cands[i].nb_moves, -alpha - 1, -alpha, empties - 1, control);
          if (sc > alpha && sc < beta)
            sc = -solve_exact_impl<IsMargin>(cands[i].nb, cands[i].nb_moves, -beta, -alpha, empties - 1, control);
        }
        if (sc > best_score) {
          best_score = sc;
          best_sq    = cands[i].sq;
          if (best_score > alpha)
            alpha = best_score;
          if constexpr (!IsMargin) {
            if (best_score >= 1)
              break;
          }
        }
      }
      return {best_sq, best_score, IsMargin};
    }

    int solve_margin_impl(const Board &board, int empties, EndgameControl *control) {
      if (empties <= 0)
        return terminal_value<true>(board);
      const Bitboard moves = board.moves();
      if (empties < 8)
        return solve_exact_impl<true>(board, moves, -65, 65, empties, control);
      const int wld = solve_exact_impl<false>(board, moves, -1, 1, empties, control);
      if (wld == 0)
        return 0;
      int lo = (wld > 0) ? 1 : -64;
      int hi = (wld > 0) ? 64 : -1;
      while (lo < hi) {
        const int mid = lo + (hi - lo + 1) / 2;
        const int sc  = solve_exact_impl<true>(board, moves, mid - 1, mid, empties, control);
        if (sc >= mid)
          lo = std::min(hi, sc);
        else
          hi = std::max(lo, std::min(mid - 1, sc));
      }
      return lo;
    }

  } // namespace

  void clear_endgame_tt() noexcept {
    for (auto &b: g_endgame_tt)
      b = {};
    for (auto &b: g_endgame_margin_tt)
      b = {};
  }

  int solve_exact_wld(const Board &board, int empties) noexcept {
    return solve_exact_impl<false>(board, board.moves(), -1, 1, empties);
  }

  int solve_exact_margin(const Board &board, int empties) noexcept {
    return solve_margin_impl(board, empties, nullptr);
  }

  std::optional<int> solve_endgame(const Board &board, int empties, bool want_margin,
                                   const EndgameLimits &limits) noexcept {
    EndgameControl control{limits};
    auto          *active = control.active() ? &control : nullptr;
    try {
      return want_margin ? solve_margin_impl(board, empties, active)
                         : solve_exact_impl<false>(board, board.moves(), -1, 1, empties, active);
    } catch (const EndgameInterrupted &) {
      return std::nullopt;
    }
  }

  RootEndgameResult solve_root_endgame(const Board &board, int empties, bool want_margin,
                                       std::span<const Square> priority_order, const EndgameLimits &limits) noexcept {
    EndgameControl control{limits};
    auto          *active  = control.active() ? &control : nullptr;
    Square         best_sq = NOMOVE;
    try {
      const auto moves = board.moves();
      return want_margin ? solve_root_impl<true>(board, moves, empties, priority_order, active, best_sq)
                         : solve_root_impl<false>(board, moves, empties, priority_order, active, best_sq);
    } catch (const EndgameInterrupted &) {
      return {best_sq, 0, false, true};
    }
  }

  bool endgame_selftest() {
    clear_endgame_tt();
    const Board full{0x5555555555555555ULL, 0xAAAAAAAAAAAAAAAAULL};
    if (solve_exact_wld(full, 0) != 0 || solve_exact_margin(full, 0) != 0)
      return false;

    const Board         late{0x1f7f00166c383f23ULL, 0x00007f281205404cULL};
    const int           late_empties = 64 - late.count();
    const EndgameLimits expired{{}, std::chrono::steady_clock::time_point::min()};
    EndgameControl      control{expired, EndgameControl::kPollInterval - 1};
    try {
      (void) solve_exact_impl<true>(late, late.moves(), -65, 65, late_empties, &control);
      return false;
    } catch (const EndgameInterrupted &) {
      if (control.nodes != EndgameControl::kPollInterval + 1)
        return false;
    }

    std::stop_source stop;
    stop.request_stop();
    const auto       moves = late.moves();
    const std::array priority{static_cast<Square>(lsb(moves & (moves - 1)))};
    for (bool margin: {false, true}) {
      if (solve_endgame(late, late_empties, margin, expired) ||
          solve_endgame(late, late_empties, margin, {stop.get_token()}))
        return false;
      const auto aborted = solve_root_endgame(late, late_empties, margin, priority, {stop.get_token()});
      if (!aborted.interrupted || aborted.exact_margin || aborted.best_move != priority[0])
        return false;
      if (solve_endgame(late, late_empties, margin, {}) != (margin ? 16 : 1))
        return false;
    }

    std::uint64_t rng     = 20260910;
    int           checked = 0, wins = 0, draws = 0, losses = 0;

    for (int trial = 0; trial < 200; ++trial) {
      Board b = Board::start();
      rng ^= rng << 13;
      rng ^= rng >> 7;
      rng ^= rng << 17;
      const int target_empties = 1 + static_cast<int>(rng % 8);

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
        const int count = popcount(moves);
        const int pick  = static_cast<int>(rng % static_cast<std::uint64_t>(count));
        Square    sq    = 0;
        for (int i = 0; i <= pick; ++i)
          sq = pop_lsb(moves);
        b = b.play(sq);
      }

      const int empties = 64 - b.count();
      if (empties <= kEndgameMaxEmpties) {
        const Bitboard occ   = b.player | b.opponent;
        const Bitboard s_pla = exact_stable_discs(b.player, occ);
        const Bitboard s_opp = exact_stable_discs(b.opponent, occ);
        if (!verify_stability_soundness(b, s_pla, s_opp, rng))
          return false;

        const int actual   = solve_exact_wld(b, empties);
        const int expected = reference_exact_outcome(b);
        if (actual != expected)
          return false;
        const int expected_margin = reference_exact_margin(b);
        if (solve_exact_margin(b, empties) != expected_margin)
          return false;
        const auto root_mar = solve_root_endgame(b, empties, true);
        const auto root_wld = solve_root_endgame(b, empties, false);
        if (!root_mar.exact_margin || root_mar.score != expected_margin || root_wld.exact_margin ||
            root_wld.score != expected)
          return false;
        if (b.moves() || b.passed().has_moves()) {
          const Board after_m = root_mar.best_move == PASS ? b.passed() : b.play(root_mar.best_move);
          const Board after_w = root_wld.best_move == PASS ? b.passed() : b.play(root_wld.best_move);
          if (-reference_exact_margin(after_m) != expected_margin || -reference_exact_outcome(after_w) != expected)
            return false;
        } else if (root_mar.best_move != NOMOVE || root_wld.best_move != NOMOVE) {
          return false;
        }
        ++checked;
        wins += (actual == 1);
        draws += (actual == 0);
        losses += (actual == -1);
      }
    }

    if (checked < 100 || !wins || !draws || !losses)
      return false;

    for (int trial = 0; trial < 8; ++trial) {
      Board b = Board::start();
      while (64 - b.count() > 10) {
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
        const int count = popcount(moves);
        int       pick  = static_cast<int>(rng % static_cast<std::uint64_t>(count));
        Square    sq    = 0;
        for (int i = 0; i <= pick; ++i)
          sq = pop_lsb(moves);
        b = b.play(sq);
      }
      const int e10 = 64 - b.count();
      if (e10 >= 8 && e10 <= 10) {
        clear_endgame_tt();
        const int m_fast = solve_exact_margin(b, e10);
        clear_endgame_tt();
        const int m_full = solve_exact_impl<true>(b, b.moves(), -65, 65, e10);
        if (m_fast != m_full)
          return false;
      }
    }

    return true;
  }

} // namespace islay
