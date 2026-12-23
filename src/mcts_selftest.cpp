#include "mcts.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "endgame.hpp"

namespace islay {
  namespace {

    class TestEvaluator final : public Evaluator {
    public:
      Evaluation       output{};
      std::uint64_t    calls{};
      std::uint64_t    cancel_on{};
      std::stop_source cancel;

      void evaluate(std::span<const Board> boards, std::span<Evaluation> outputs, std::stop_token) override {
        if (boards.size() != outputs.size())
          throw std::logic_error("mismatched evaluation batch");
        ++calls;
        if (calls == cancel_on)
          cancel.request_stop();
        for (std::size_t i = 0; i < boards.size(); ++i) {
          if (game_status(boards[i]).terminal())
            throw std::logic_error("terminal position sent to evaluator");
          outputs[i] = output;
        }
      }
    };

    bool close(double a, double b) { return std::abs(a - b) < 1e-6; }

    int exact_outcome(const Board &board) {
      auto moves = board.moves();
      if (!moves) {
        if (board.passed().has_moves())
          return -exact_outcome(board.passed());
        const int margin = popcount(board.player) - popcount(board.opponent);
        return (margin > 0) - (margin < 0);
      }
      int best = -1;
      while (moves)
        best = std::max(best, -exact_outcome(board.play(pop_lsb(moves))));
      return best;
    }

    class ExactTestEvaluator final : public Evaluator {
    public:
      void evaluate(std::span<const Board> boards, std::span<Evaluation> outputs, std::stop_token) override {
        for (std::size_t i = 0; i < boards.size(); ++i) {
          if (boards[i].count() < 61)
            throw std::logic_error("exact test oracle called outside small endgame");
          outputs[i]       = {};
          outputs[i].value = static_cast<float>(exact_outcome(boards[i]));
        }
      }
    };

    bool valid_result(const Board &board, const MctsResult &result, const MctsLimits &limits) {
      const auto status = game_status(board);
      if (result.tree_bytes > limits.tree_bytes || result.simulations > limits.simulations ||
          result.action_count != status.action_count() || !std::isfinite(result.value) || std::abs(result.value) > 1 ||
          result.elapsed_us < 0)
        return false;
      if (status.terminal())
        return result.reason == MctsStop::Terminal && result.best_move == NOMOVE && result.value == status.value &&
               !result.simulations && !result.evaluations;
      if (!status.legal(result.best_move))
        return false;
      std::uint64_t visits      = 0;
      double        probability = 0, sum = 0;
      for (int i = 0; i < result.action_count; ++i) {
        const auto &action = result.actions[i];
        if (!status.legal(action.action) || action.prior < 0 || !std::isfinite(action.prior) ||
            !std::isfinite(action.value) || std::abs(action.value) > 1 ||
            (i && action.action <= result.actions[i - 1].action))
          return false;
        visits += action.visits;
        probability += action.prior;
        sum += action.visits * action.value;
      }
      if (visits != result.simulations || !close(probability, 1) || (visits && !close(sum / visits, result.value)))
        return false;
      Board pv = board;
      for (int i = 0; i < result.pv_length; ++i) {
        if (!try_play(pv, result.pv[i], pv))
          return false;
      }
      return !result.pv_length || result.pv[0] == result.best_move;
    }

    bool same_tree(const MctsResult &a, const MctsResult &b) {
      if (a.best_move != b.best_move || a.value != b.value || a.simulations != b.simulations ||
          a.evaluations != b.evaluations || a.nodes != b.nodes || a.action_count != b.action_count ||
          a.pv_length != b.pv_length)
        return false;
      for (int i = 0; i < a.action_count; ++i) {
        if (a.actions[i].action != b.actions[i].action || a.actions[i].visits != b.actions[i].visits ||
            a.actions[i].prior != b.actions[i].prior || a.actions[i].value != b.actions[i].value)
          return false;
      }
      for (int i = 0; i < a.pv_length; ++i) {
        if (a.pv[i] != b.pv[i])
          return false;
      }
      return true;
    }
  } // namespace

  bool mcts_selftest() {
    try {
      MctsLimits limits;
      limits.simulations = 128;
      limits.tree_bytes  = 1024 * 1024;
      TestEvaluator evaluator;
      const Board   start    = Board::start();
      const auto    baseline = mcts_search(start, Rule::Othello, evaluator, limits);
      if (!valid_result(start, baseline, limits) || baseline.simulations != 128 ||
          baseline.reason != MctsStop::SimulationLimit || baseline.evaluations != 129 ||
          !same_tree(baseline, mcts_search(start, Rule::Othello, evaluator, limits)))
        return false;

      for (int i = 0; i < baseline.action_count; ++i) {
        if (baseline.actions[i].visits != 32 || baseline.actions[i].prior != 0.25f)
          return false;
      }

      RootExploration exploration;
      exploration.noise[19]    = 1;
      exploration.fraction     = 1;
      auto noisy_limits        = limits;
      noisy_limits.simulations = 0;
      noisy_limits.exploration = &exploration;
      const auto noisy         = mcts_search(start, Rule::Othello, evaluator, noisy_limits);
      for (int i = 0; i < noisy.action_count; ++i) {
        const auto &a = noisy.actions[i];
        if (noisy.network_priors[a.action] != 0.25f || a.prior != (a.action == 19 ? 1 : 0))
          return false;
      }
      exploration.fraction     = 0;
      noisy_limits.simulations = limits.simulations;
      if (!same_tree(baseline, mcts_search(start, Rule::Othello, evaluator, noisy_limits)))
        return false;
      for (int test = 0; test < 4; ++test) {
        exploration           = {};
        exploration.noise[19] = 1;
        if (test == 0)
          exploration.fraction = -1;
        if (test == 1)
          exploration.noise[0] = 1;
        if (test == 2)
          exploration.noise[19] = 0.5f;
        if (test == 3)
          exploration.noise[19] = std::numeric_limits<float>::quiet_NaN();
        bool rejected = false;
        try {
          (void) mcts_search(start, Rule::Othello, evaluator, noisy_limits);
        } catch (const std::invalid_argument &) {
          rejected = true;
        }
        if (!rejected)
          return false;
      }

      for (const Board board: {Board{~Bitboard{0}, 0}, Board{0, ~Bitboard{0}}, Board{1, 0}, Board{0, 1},
                               Board{0xffffffffULL, 0xffffffff00000000ULL}, Board{0, 0}}) {
        const auto calls = evaluator.calls;
        if (!valid_result(board, mcts_search(board, Rule::Othello, evaluator, limits), limits) ||
            calls != evaluator.calls)
          return false;
      }

      for (const Board board: {Board{1, 2}, Board{1, ~Bitboard{5}}}) {
        const auto result = mcts_search(board, Rule::Othello, evaluator, limits);
        if (!valid_result(board, result, limits) || result.best_move != 2 || result.evaluations != 1 ||
            result.simulations != limits.simulations || result.value != (board.opponent == 2 ? 1 : -1))
          return false;
      }

      const Board forced{2, 1};
      evaluator.output.value = 0.5f;
      limits.simulations     = 1;
      auto result            = mcts_search(forced, Rule::Othello, evaluator, limits);
      if (!valid_result(forced, result, limits) || result.best_move != PASS || result.value != -0.5 ||
          result.actions[0].visits != 1 || result.actions[0].prior != 1)
        return false;
      limits.simulations = 2;
      result             = mcts_search(forced, Rule::Othello, evaluator, limits);
      if (!valid_result(forced, result, limits) || result.value != -0.75 || result.evaluations != 2 ||
          result.pv_length != 2 || result.pv[0] != PASS || result.pv[1] != 2)
        return false;
      limits.simulations = 1;
      result             = mcts_search(start, Rule::Othello, evaluator, limits);
      if (result.value != -0.5 || result.actions[0].visits != 1)
        return false;

      evaluator.output = {};
      evaluator.output.logits.fill(10000);
      auto moves = start.moves();
      while (moves)
        evaluator.output.logits[pop_lsb(moves)] = -10000;
      evaluator.output.logits[37] = -9990;
      limits.simulations          = 0;
      result                      = mcts_search(start, Rule::Othello, evaluator, limits);
      if (!valid_result(start, result, limits) || result.best_move != 37 || result.simulations ||
          result.evaluations != 1 || result.actions[2].prior < 0.999f)
        return false;
      limits.simulations = 1;
      result             = mcts_search(start, Rule::Othello, evaluator, limits);
      if (result.actions[2].visits != 1)
        return false;

      evaluator.output   = {};
      limits.simulations = 1000;
      for (const std::size_t bytes: {std::size_t{0}, std::size_t{1}, std::size_t{4096}}) {
        limits.tree_bytes = bytes;
        result            = mcts_search(start, Rule::Othello, evaluator, limits);
        if (!valid_result(start, result, limits) || result.reason != MctsStop::MemoryLimit ||
            result.simulations == limits.simulations || (bytes < 2 && result.evaluations))
          return false;
      }
      limits.tree_bytes = 1024 * 1024;
      limits.deadline   = MctsClock::now();
      result            = mcts_search(start, Rule::Othello, evaluator, limits);
      if (!valid_result(start, result, limits) || result.reason != MctsStop::Deadline || result.evaluations)
        return false;
      limits.deadline = MctsClock::time_point::max();
      for (std::uint64_t cancel_on: {0, 1, 2, 5}) {
        TestEvaluator cancelled;
        cancelled.cancel_on = cancel_on;
        if (!cancel_on)
          cancelled.cancel.request_stop();
        result               = mcts_search(start, Rule::Othello, cancelled, limits, cancelled.cancel.get_token());
        const auto completed = cancel_on > 1 ? cancel_on - 2 : 0;
        if (!valid_result(start, result, limits) || result.reason != MctsStop::Cancelled ||
            result.simulations != completed || result.evaluations != cancel_on)
          return false;
      }

      for (int test = 0; test < 5; ++test) {
        evaluator.output = {};
        if (test == 0)
          evaluator.output.value = std::numeric_limits<float>::quiet_NaN();
        else if (test == 1)
          evaluator.output.value = 1.01f;
        else if (test == 2)
          evaluator.output.value = -1.01f;
        else
          evaluator.output.logits[test == 3 ? 0 : 19] = std::numeric_limits<float>::infinity();
        bool rejected = false;
        try {
          (void) mcts_search(start, Rule::Othello, evaluator, limits);
        } catch (const std::runtime_error &) {
          rejected = true;
        }
        if (!rejected)
          return false;
      }
      evaluator.output = {};
      for (int test = 0; test < 5; ++test) {
        auto invalid = limits;
        if (test == 2)
          invalid.c_puct = -1;
        if (test == 3)
          invalid.c_puct = std::numeric_limits<double>::quiet_NaN();
        if (test == 4)
          invalid.c_puct = std::numeric_limits<double>::infinity();
        bool rejected = false;
        try {
          (void) mcts_search(test == 1 ? Board{1, 1} : start, test == 0 ? Rule::Reversi : Rule::Othello, evaluator,
                             invalid);
        } catch (const std::invalid_argument &) {
          rejected = true;
        }
        if (!rejected)
          return false;
      }

      constexpr std::array<Board, 5> positions{{{240652910592ULL, 370411524ULL},
                                                {141013910561792ULL, 2314885659704166404ULL},
                                                {8024582863072280ULL, 2314986746359087110ULL},
                                                {80817503139037048ULL, 3486033126843646080ULL},
                                                {2455651727219126272ULL, 576743339727456007ULL}}};
      limits.simulations = 256;
      for (const auto &position: positions) {
        for (int s = 0; s < 8; ++s) {
          const auto board = position.symmetry(s);
          result           = mcts_search(board, Rule::Othello, evaluator, limits);
          if (!valid_result(board, result, limits) || result.simulations != limits.simulations ||
              !same_tree(result, mcts_search(board, Rule::Othello, evaluator, limits)))
            return false;
        }
      }
      ExactTestEvaluator exact;
      std::uint64_t      rng     = 0x9e3779b97f4a7c15ULL;
      int                checked = 0, draws = 0, mixed = 0;
      limits.simulations = 2048;
      for (int game = 0; game < 64; ++game) {
        Board board = start;
        while (board.count() < 61 && !game_status(board).terminal()) {
          auto moves = board.moves();
          if (!moves) {
            board = board.passed();
            continue;
          }
          rng ^= rng << 13;
          rng ^= rng >> 7;
          rng ^= rng << 17;
          auto skip = rng % popcount(moves);
          while (skip--)
            moves &= moves - 1;
          board = board.play(lsb(moves));
        }
        if (game_status(board).terminal())
          continue;
        const int expected = exact_outcome(board);
        result             = mcts_search(board, Rule::Othello, exact, limits);
        Board child;
        if (!valid_result(board, result, limits) || !try_play(board, result.best_move, child) ||
            -exact_outcome(child) != expected)
          return false;
        ++checked;
        draws += expected == 0;
        auto moves = board.moves();
        while (moves) {
          if (-exact_outcome(board.play(pop_lsb(moves))) != expected) {
            ++mixed;
            break;
          }
        }
      }
      if (checked < 32 || !draws || !mixed)
        return false;

      {
        MctsTree    tree;
        const Board start = Board::start();
        MctsLimits  test_limits;
        test_limits.simulations = 64;
        test_limits.tree_bytes  = 1024 * 1024;

        const auto res1 = mcts_search(start, Rule::Othello, evaluator, test_limits, {}, &tree);
        if (tree.empty() || tree.node_count() < 2 || tree.root_visits() != 64 || tree.root_board() != start)
          return false;

        const Square best1 = res1.best_move;
        const Board  next1 = start.play(best1);
        if (!tree.can_reuse(next1))
          return false;

        std::uint64_t child_visits = 0;
        for (int i = 0; i < res1.action_count; ++i) {
          if (res1.actions[i].action == best1) {
            child_visits = res1.actions[i].visits;
            break;
          }
        }
        if (child_visits == 0)
          return false;

        const auto res2 = mcts_search(next1, Rule::Othello, evaluator, test_limits, {}, &tree);
        if (tree.empty() || res2.simulations != child_visits + 64 || tree.root_board() != next1)
          return false;

        const Board arbitrary{1, 0};
        if (tree.can_reuse(arbitrary))
          return false;

        tree.clear();
        if (!tree.empty() || tree.node_count() != 0 || tree.root_visits() != 0)
          return false;
      }

      {
        Options options;
        if (options.mcts_adaptive_time || !apply_option(options, "MctsAdaptiveTime", "true") ||
            !options.mcts_adaptive_time || apply_option(options, "MctsAdaptiveTime", "invalid") ||
            !apply_option(options, "MctsAdaptiveTime", "false") || options.mcts_adaptive_time)
          return false;
        if (options.mcts_root_halving || !apply_option(options, "MctsRootHalving", "true") ||
            !options.mcts_root_halving)
          return false;

        TestEvaluator ranked;
        ranked.output.logits[19] = 2.0f;
        ranked.output.logits[26] = 1.0f;
        MctsLimits halving_limits = limits;
        halving_limits.root_halving = true;
        halving_limits.simulations = 8;
        for (int batch: {1, 12}) {
          halving_limits.batch_size = batch;
          const auto result = mcts_search(start, Rule::Othello, ranked, halving_limits);
          if (!valid_result(start, result, halving_limits) || result.best_move != 19 || result.simulations != 8 ||
              result.actions[0].visits != 3 || result.actions[1].visits != 3 ||
              result.actions[2].visits != 1 || result.actions[3].visits != 1)
            return false;
        }
      }

      {
        if (Options{}.mcts_batch != 12)
          return false;

        TestEvaluator batch_eval;
        MctsLimits    batch_limits;
        batch_limits.simulations = 64;
        batch_limits.batch_size  = 4;
        batch_limits.tree_bytes  = 1024 * 1024;

        const auto batch_res = mcts_search(start, Rule::Othello, batch_eval, batch_limits);
        if (!valid_result(start, batch_res, batch_limits) || batch_res.simulations != 64 || batch_eval.calls == 0)
          return false;

        batch_limits.async_batch = true;
        batch_limits.simulations = 67;
        const auto overlapped = mcts_search(start, Rule::Othello, batch_eval, batch_limits);
        if (!valid_result(start, overlapped, batch_limits) || overlapped.simulations != 67)
          return false;

        TestEvaluator cancelled_eval;
        cancelled_eval.cancel_on = 2;
        const auto cancelled =
                mcts_search(start, Rule::Othello, cancelled_eval, batch_limits, cancelled_eval.cancel.get_token());
        if (!valid_result(start, cancelled, batch_limits) || cancelled.reason != MctsStop::Cancelled)
          return false;

        MctsLimits mem_limits = batch_limits;
        mem_limits.async_batch = false;
        mem_limits.simulations = 64;
        mem_limits.batch_size = 8;
        mem_limits.tree_bytes = 4096;
        const auto mem_res    = mcts_search(start, Rule::Othello, batch_eval, mem_limits);
        if (!valid_result(start, mem_res, mem_limits) || mem_res.reason != MctsStop::MemoryLimit ||
            mem_res.simulations >= 64)
          return false;

        mem_limits.async_batch = true;
        mem_limits.tree_bytes = 512;
        const auto async_mem = mcts_search(start, Rule::Othello, batch_eval, mem_limits);
        if (!valid_result(start, async_mem, mem_limits) || async_mem.reason != MctsStop::MemoryLimit)
          return false;

        auto bad_limits       = batch_limits;
        bad_limits.batch_size = 0;
        bool rejected         = false;
        try {
          (void) mcts_search(start, Rule::Othello, batch_eval, bad_limits);
        } catch (const std::invalid_argument &) {
          rejected = true;
        }
        if (!rejected)
          return false;

        bad_limits.batch_size = 65;
        rejected              = false;
        try {
          (void) mcts_search(start, Rule::Othello, batch_eval, bad_limits);
        } catch (const std::invalid_argument &) {
          rejected = true;
        }
        if (!rejected)
          return false;
      }

      {
        if (MctsLimits{}.tactical_bias)
          return false;

        TestEvaluator bias_eval;
        MctsLimits    bias_limits;
        bias_limits.simulations   = 0;
        bias_limits.tactical_bias = true;

        Board corner_pos{0, 0};
        corner_pos.player   = square_bb(36) | square_bb(44);
        corner_pos.opponent = square_bb(27) | square_bb(18) | square_bb(9) | square_bb(37);

        const auto biased_corner   = mcts_search(corner_pos, Rule::Othello, bias_eval, bias_limits);
        bias_limits.tactical_bias  = false;
        const auto unbiased_corner = mcts_search(corner_pos, Rule::Othello, bias_eval, bias_limits);

        if (biased_corner.network_priors[0] <= unbiased_corner.network_priors[0] ||
            !close(unbiased_corner.network_priors[0], 1.0f / 3.0f))
          return false;

        Board xsq_pos{0, 0};
        xsq_pos.player   = square_bb(27) | square_bb(28);
        xsq_pos.opponent = square_bb(18) | square_bb(35);

        bias_limits.tactical_bias = true;
        const auto biased_xsq     = mcts_search(xsq_pos, Rule::Othello, bias_eval, bias_limits);
        bias_limits.tactical_bias = false;
        const auto unbiased_xsq   = mcts_search(xsq_pos, Rule::Othello, bias_eval, bias_limits);

        if (biased_xsq.network_priors[9] >= unbiased_xsq.network_priors[9] ||
            !close(unbiased_xsq.network_priors[9], 1.0f / 3.0f))
          return false;
      }

      {
        if (!MctsLimits{}.q_aware_early_stop || !Options{}.mcts_q_aware_stop ||
            MctsLimits{}.endgame_solver_empties != 16 || MctsLimits{}.endgame_margin_empties != 12)
          return false;

        for (int bad_margin: {-1, 65}) {
          auto bad                   = limits;
          bad.endgame_margin_empties = bad_margin;
          bool rejected              = false;
          try {
            (void) mcts_search(start, Rule::Othello, evaluator, bad);
          } catch (const std::invalid_argument &) {
            rejected = true;
          }
          if (!rejected)
            return false;
        }

        const Board   forced_loss{0x03051b31103c02beULL, 0xf8f2e4ceefc3fd00ULL};
        TestEvaluator loss_eval;
        loss_eval.output.logits.fill(0.0f);
        loss_eval.output.logits[6] = 20.0f;
        MctsLimits loss_limits;
        loss_limits.endgame_solver_empties = 2;
        loss_limits.tactical_bias          = false;
        loss_limits.simulations            = 32;
        const auto loss_res                = mcts_search(forced_loss, Rule::Othello, loss_eval, loss_limits);
        if (!valid_result(forced_loss, loss_res, loss_limits) || loss_res.best_move != 0)
          return false;

        MctsLimits wld_limits;
        wld_limits.endgame_solver_empties = 3;
        wld_limits.endgame_margin_empties = 2;
        wld_limits.tactical_bias          = false;
        wld_limits.simulations            = 16;
        const auto wld_res                = mcts_search(forced_loss, Rule::Othello, loss_eval, wld_limits);
        if (!valid_result(forced_loss, wld_res, wld_limits) || !close(wld_res.value, -1.0))
          return false;

        MctsLimits root_mar_limits;
        root_mar_limits.root_endgame_empties = 18;
        root_mar_limits.simulations          = 64;
        TestEvaluator root_eval;
        const auto    root_mar_res = mcts_search(forced_loss, Rule::Othello, root_eval, root_mar_limits);
        const int     fl_exact     = solve_exact_margin(forced_loss, 64 - forced_loss.count());
        if (!valid_result(forced_loss, root_mar_res, root_mar_limits) || root_mar_res.best_move != 0 ||
            root_mar_res.evaluations != 0 || root_mar_res.simulations != 1 || root_eval.calls != 0 ||
            root_mar_res.exact_margin != fl_exact)
          return false;

        RootExploration root_exp;
        root_exp.fraction    = 0.25f;
        const auto fl_status = game_status(forced_loss);
        const int  fl_cnt    = fl_status.action_count();
        auto       fl_moves  = fl_status.moves;
        while (fl_moves)
          root_exp.noise[pop_lsb(fl_moves)] = 1.0f / fl_cnt;
        root_mar_limits.exploration = &root_exp;
        const auto selfplay_res     = mcts_search(forced_loss, Rule::Othello, root_eval, root_mar_limits);
        if (!valid_result(forced_loss, selfplay_res, root_mar_limits) || selfplay_res.simulations != 64 ||
            root_eval.calls == 0 || selfplay_res.exact_margin != fl_exact ||
            selfplay_res.actions[0].exact_margin == kNoExactMargin)
          return false;

        Board pos17 = start;
        rng         = 0x12345678ULL;
        while (64 - pos17.count() > 17) {
          auto pm = pos17.moves();
          if (!pm) {
            pos17 = pos17.passed();
            continue;
          }
          rng ^= rng << 13;
          rng ^= rng >> 7;
          rng ^= rng << 17;
          auto k = rng % popcount(pm);
          while (k--)
            pm &= pm - 1;
          pos17 = pos17.play(pop_lsb(pm));
        }
        if (64 - pos17.count() == 17 && game_status(pos17).action_count() > 1) {
          TestEvaluator eval17;
          MctsLimits    limits17;
          limits17.root_endgame_empties = 18;
          limits17.simulations          = 64;
          const auto res17              = mcts_search(pos17, Rule::Othello, eval17, limits17);
          const int  expected_w17       = solve_exact_wld(pos17, 17);
          Board      child17;
          if (!valid_result(pos17, res17, limits17) || res17.evaluations != 1 || res17.simulations != 1 ||
              eval17.calls != 1 || !try_play(pos17, res17.best_move, child17) ||
              -solve_exact_wld(child17, 64 - child17.count()) != expected_w17)
            return false;
        }
      }

      return true;
    } catch (...) {
      return false;
    }
  }

} // namespace islay
