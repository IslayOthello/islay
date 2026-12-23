#ifndef ISLAY_MCTS_HPP
#define ISLAY_MCTS_HPP

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

#include "evaluator.hpp"
#include "options.hpp"

namespace islay {

  using MctsClock                             = std::chrono::steady_clock;
  inline constexpr int         kMctsMaxPly    = 128;
  inline constexpr std::int8_t kNoExactMargin = -128;

  struct RootExploration {
    std::array<float, kPolicySize> noise{};
    double                         fraction = 0.25;
  };

  struct MctsResult;

  struct MctsLimits {
    std::uint64_t                           simulations            = 800;
    std::size_t                             tree_bytes             = 64 * 1024 * 1024;
    MctsClock::time_point                   deadline               = MctsClock::time_point::max();
    MctsClock::time_point                   soft_deadline          = MctsClock::time_point::max();
    double                                  c_puct                 = 1.5;
    const RootExploration                  *exploration            = nullptr;
    int                                     endgame_solver_empties = 16;
    int                                     endgame_margin_empties = 12;
    int                                     root_endgame_empties   = 0;
    int                                     batch_size             = 1;
    bool                                    q_aware_early_stop     = true;
    bool                                    root_halving          = false;
    bool                                    async_batch           = false;
    bool                                    stop_on_proven         = false;
    bool                                    tactical_bias          = false;
    double                                  fpu_reduction          = 0.2;
    std::function<void(const MctsResult &)> progress;
  };

  enum class MctsStop { SimulationLimit, Deadline, Cancelled, MemoryLimit, Terminal };

  struct RootAction {
    Square        action = NOMOVE;
    float         prior{};
    std::uint64_t visits{};
    double        value{};
    std::int8_t   exact_margin = kNoExactMargin;
  };

  struct MctsResult {
    Square                              best_move = NOMOVE;
    MctsStop                            reason    = MctsStop::SimulationLimit;
    std::uint64_t                       simulations{};
    std::uint64_t                       evaluations{};
    std::size_t                         nodes{};
    std::size_t                         tree_bytes{};
    double                              value{};
    double                              elapsed_us{};
    std::int8_t                         exact_margin = kNoExactMargin;
    std::array<RootAction, kPolicySize> actions{};
    std::array<float, kPolicySize>      network_priors{};
    int                                 action_count{};
    std::array<Square, kMctsMaxPly>     pv{};
    int                                 pv_length{};
  };

  class MctsTree {
  public:
    MctsTree();
    ~MctsTree();
    MctsTree(MctsTree &&) noexcept;
    MctsTree &operator=(MctsTree &&) noexcept;

    void                        clear() noexcept;
    [[nodiscard]] bool          empty() const noexcept;
    [[nodiscard]] std::size_t   node_count() const noexcept;
    [[nodiscard]] std::uint64_t root_visits() const noexcept;
    [[nodiscard]] const Board  &root_board() const noexcept;
    [[nodiscard]] bool          can_reuse(const Board &target) const noexcept;
    [[nodiscard]] std::uint64_t subtree_visits(const Board &target) const noexcept;

    struct Impl;
    [[nodiscard]] Impl       *impl() noexcept { return impl_.get(); }
    [[nodiscard]] const Impl *impl() const noexcept { return impl_.get(); }

  private:
    std::unique_ptr<Impl> impl_;
  };

  [[nodiscard]] MctsResult mcts_search(const Board &board, Rule rule, Evaluator &evaluator,
                                       const MctsLimits &limits = {}, std::stop_token stop = {},
                                       MctsTree *tree = nullptr);
  [[nodiscard]] std::size_t mcts_max_expansion_bytes() noexcept;
  [[nodiscard]] bool       mcts_selftest();

} // namespace islay

#endif
