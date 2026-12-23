#include "mcts.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

#include "endgame.hpp"
#include "hash.hpp"

namespace islay {

  using Index = std::uint32_t;
  enum class State : std::uint8_t { Fresh, Expanded, Terminal };
  enum class Proven : std::uint8_t { Unknown = 0, Win = 1, Loss = 2, Draw = 3 };

  struct Node {
    std::uint64_t visits{};
    double        value_sum{};
    float         prior{};
    Index         first_child{};
    std::uint8_t  action = NOMOVE;
    std::uint8_t  child_count{};
    float         terminal_value{};
    State         state        = State::Fresh;
    Proven        proven       = Proven::Unknown;
    std::int8_t   exact_margin = kNoExactMargin;
  };

  struct alignas(16) MctsTTEntry {
    std::uint64_t key         = 0;
    float         q_value     = 0;
    std::uint32_t visits      = 0;
    std::uint8_t  best_action = NOMOVE;
    std::uint8_t  pad         = 0;
    std::uint16_t gen         = 0;
  };

  struct MctsTree::Impl {
    std::vector<Node>              nodes;
    std::vector<MctsTTEntry>       tt;
    Board                          root_board{};
    bool                           valid  = false;
    std::uint16_t                  tt_gen = 0;
    std::array<float, kPolicySize> root_network_priors{};
  };

  namespace {

    class BatchInference {
    public:
      explicit BatchInference(Evaluator &evaluator) : worker_([this, &evaluator](std::stop_token shutdown) {
        std::unique_lock lock(mutex_);
        while (ready_.wait(lock, shutdown, [&] { return pending_; })) {
          lock.unlock();
          try {
            evaluator.evaluate(boards_, outputs_, cancel_.get_token());
          } catch (...) {
            error_ = std::current_exception();
          }
          lock.lock();
          pending_ = false;
          ready_.notify_all();
        }
      }) {}

      ~BatchInference() { cancel_.request_stop(); }

      void submit(std::span<const Board> boards, std::span<Evaluation> outputs) {
        const std::lock_guard lock(mutex_);
        boards_   = boards;
        outputs_  = outputs;
        pending_  = true;
        ready_.notify_all();
      }

      void wait(MctsClock::time_point deadline, std::stop_token stop) {
        std::unique_lock lock(mutex_);
        const auto done = [&] { return !pending_; };
        const bool completed = deadline == MctsClock::time_point::max() ? ready_.wait(lock, stop, done)
                                                                        : ready_.wait_until(lock, stop, deadline, done);
        if (!completed) {
          lock.unlock();
          cancel_.request_stop();
          lock.lock();
          ready_.wait(lock, done);
        }
        if (error_)
          std::rethrow_exception(error_);
      }

    private:
      std::mutex                  mutex_;
      std::condition_variable_any ready_;
      std::span<const Board>      boards_;
      std::span<Evaluation>       outputs_;
      std::stop_source            cancel_;
      std::exception_ptr          error_;
      bool                        pending_ = false;
      std::jthread                worker_;
    };

    Index find_subtree(const std::vector<Node> &nodes, Index cur_idx, const Board &cur_board, const Board &target,
                       int depth_limit, bool is_root = true) {
      if (!is_root && cur_board == target)
        return (nodes[cur_idx].state == State::Expanded && nodes[cur_idx].proven == Proven::Unknown)
                       ? cur_idx
                       : std::numeric_limits<Index>::max();
      if (depth_limit <= 0 || cur_idx >= nodes.size() || nodes[cur_idx].state != State::Expanded)
        return std::numeric_limits<Index>::max();
      const auto &cur_node = nodes[cur_idx];
      for (Index i = cur_node.first_child; i < cur_node.first_child + cur_node.child_count; ++i) {
        if (i >= nodes.size())
          break;
        const auto  action     = nodes[i].action;
        const Board next_board = action == PASS ? cur_board.passed() : cur_board.play(action);
        if (next_board == target)
          return (nodes[i].state == State::Expanded && nodes[i].proven == Proven::Unknown)
                         ? i
                         : std::numeric_limits<Index>::max();
        if (depth_limit > 1) {
          const Index sub = find_subtree(nodes, i, next_board, target, depth_limit - 1, false);
          if (sub != std::numeric_limits<Index>::max())
            return sub;
        }
      }
      return std::numeric_limits<Index>::max();
    }

    void re_root_tree(std::vector<Node> &nodes, Index root_idx) {
      if (root_idx == 0 || root_idx >= nodes.size())
        return;

      std::vector<Node> new_nodes;
      new_nodes.reserve(nodes.size());

      Node new_root      = nodes[root_idx];
      new_root.value_sum = -new_root.value_sum;
      new_root.action    = NOMOVE;
      new_nodes.push_back(new_root);

      std::vector<std::pair<Index, Index>> queue;
      queue.push_back({root_idx, 0});

      std::size_t head = 0;
      while (head < queue.size()) {
        const auto [old_idx, new_idx] = queue[head++];
        const auto &old_node          = nodes[old_idx];
        if (old_node.state == State::Expanded && old_node.child_count > 0 &&
            old_node.first_child + old_node.child_count <= nodes.size()) {
          const Index new_first          = static_cast<Index>(new_nodes.size());
          new_nodes[new_idx].first_child = new_first;
          for (Index c = 0; c < old_node.child_count; ++c) {
            const Index old_child_idx = old_node.first_child + c;
            const Index new_child_idx = static_cast<Index>(new_nodes.size());
            new_nodes.push_back(nodes[old_child_idx]);
            queue.push_back({old_child_idx, new_child_idx});
          }
        } else {
          new_nodes[new_idx].first_child = 0;
          new_nodes[new_idx].child_count = 0;
        }
      }
      nodes = std::move(new_nodes);
    }

  } // namespace

  MctsTree::MctsTree() : impl_(std::make_unique<Impl>()) {}
  MctsTree::~MctsTree()                               = default;
  MctsTree::MctsTree(MctsTree &&) noexcept            = default;
  MctsTree &MctsTree::operator=(MctsTree &&) noexcept = default;

  void MctsTree::clear() noexcept {
    if (impl_) {
      impl_->nodes.clear();
      impl_->tt.clear();
      impl_->valid  = false;
      impl_->tt_gen = 0;
    }
  }

  bool MctsTree::empty() const noexcept { return !impl_ || !impl_->valid || impl_->nodes.empty(); }

  std::size_t MctsTree::node_count() const noexcept { return (impl_ && impl_->valid) ? impl_->nodes.size() : 0; }

  std::uint64_t MctsTree::root_visits() const noexcept {
    return (impl_ && impl_->valid && !impl_->nodes.empty()) ? impl_->nodes[0].visits : 0;
  }

  const Board &MctsTree::root_board() const noexcept {
    static const Board kEmptyBoard{};
    return (impl_ && impl_->valid) ? impl_->root_board : kEmptyBoard;
  }

  bool MctsTree::can_reuse(const Board &target) const noexcept {
    if (empty())
      return false;
    constexpr Index kNone = std::numeric_limits<Index>::max();
    return find_subtree(impl_->nodes, 0, impl_->root_board, target, 4) != kNone;
  }

  std::uint64_t MctsTree::subtree_visits(const Board &target) const noexcept {
    if (empty())
      return 0;
    constexpr Index kNone = std::numeric_limits<Index>::max();
    const Index     idx   = find_subtree(impl_->nodes, 0, impl_->root_board, target, 4);
    return (idx != kNone && idx < impl_->nodes.size()) ? impl_->nodes[idx].visits : 0;
  }

  namespace {

    constexpr double kCpuctBase = 19652.0;

    float margin_value(int margin) noexcept {
      return static_cast<float>(std::tanh(static_cast<double>(margin) / 15.0));
    }

    float network_value(const Evaluation &output) noexcept {
      return std::clamp(output.value + 0.1f * output.margin, -1.0f, 1.0f);
    }

    void validate_evaluation(const Evaluation &output) {
      if (!std::isfinite(output.value) || output.value < -1 || output.value > 1 || !std::isfinite(output.margin) ||
          output.margin < -1 || output.margin > 1 ||
          !std::all_of(output.logits.begin(), output.logits.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("MCTS evaluator returned invalid logits/value");
    }

    void softmax_priors(std::span<const Square> actions, const std::array<float, kPolicySize> &logits,
                        std::span<float> priors) noexcept {
      float maximum = logits[actions[0]];
      for (std::size_t i = 1; i < actions.size(); ++i)
        maximum = std::max(maximum, logits[actions[i]]);
      double total = 0.0;
      for (std::size_t i = 0; i < actions.size(); ++i) {
        const double p = std::exp(static_cast<double>(logits[actions[i]]) - maximum);
        priors[i]      = static_cast<float>(p);
        total += p;
      }
      const float inv_total = static_cast<float>(1.0 / total);
      for (std::size_t i = 0; i < actions.size(); ++i)
        priors[i] *= inv_total;
    }

    class Search {
    public:
      Search(const Board &board, Evaluator &evaluator, const MctsLimits &limits, std::stop_token stop,
             MctsTree *tree = nullptr) :
          board_(board), evaluator_(evaluator), limits_(limits), stop_(stop), tree_(tree) {}

      MctsResult run() {
        const auto start         = MctsClock::now();
        auto       last_progress = start;
        const auto status        = game_status(board_);
        auto       moves         = status.moves;
        while (moves)
          result_.actions[result_.action_count++].action = pop_lsb(moves);
        if (status.forced_pass)
          result_.actions[result_.action_count++].action = PASS;
        if (status.terminal()) {
          result_.value        = status.value;
          result_.exact_margin = static_cast<std::int8_t>(popcount(board_.player) - popcount(board_.opponent));
          result_.reason       = MctsStop::Terminal;
          if (tree_)
            tree_->clear();
        } else {
          for (int i = 0; i < result_.action_count; ++i)
            result_.actions[i].prior = 1.0f / result_.action_count;
          result_.best_move = result_.actions[0].action;
          if (!interrupted()) {
            const auto capacity = std::min(limits_.tree_bytes / sizeof(Node),
                                           static_cast<std::size_t>(std::numeric_limits<Index>::max()));
            if (capacity < 1 + static_cast<std::size_t>(status.action_count())) {
              result_.reason = MctsStop::MemoryLimit;
              if (tree_)
                tree_->clear();
            } else if (try_solve_root_endgame(status)) {
              result_.elapsed_us = std::chrono::duration<double, std::micro>(MctsClock::now() - start).count();
              return result_;
            } else {
              bool reused = false;
              if (tree_ && tree_->can_reuse(board_)) {
                constexpr Index kNone  = std::numeric_limits<Index>::max();
                const Index target_idx = find_subtree(tree_->impl()->nodes, 0, tree_->impl()->root_board, board_, 4);
                if (target_idx != kNone && tree_->impl()->nodes[target_idx].state == State::Expanded) {
                  re_root_tree(tree_->impl()->nodes, target_idx);
                  nodes_ = std::move(tree_->impl()->nodes);
                  if (nodes_.capacity() < capacity)
                    nodes_.reserve(capacity);
                  result_.tree_bytes = nodes_.capacity() * sizeof(Node);
                  reused             = true;
                }
              }
              init_tt(reused);

              if (!reused) {
                thread_local std::vector<Node> tls_nodes;
                nodes_ = std::move(tls_nodes);
                nodes_.clear();
                if (nodes_.capacity() < capacity)
                  nodes_.reserve(capacity);
                result_.tree_bytes = nodes_.capacity() * sizeof(Node);
                if (result_.tree_bytes > limits_.tree_bytes)
                  throw std::runtime_error("MCTS allocator exceeded arena budget");
                nodes_.emplace_back();
                float root_value = 0;
                if (!expand(0, board_, status, root_value)) {
                  collect();
                  if (tree_)
                    tree_->clear();
                  else {
                    thread_local std::vector<Node> tls_back;
                    tls_back = std::move(nodes_);
                  }
                  result_.elapsed_us = std::chrono::duration<double, std::micro>(MctsClock::now() - start).count();
                  return result_;
                }
                result_.value = root_value;
              } else {
                if (nodes_[0].state == State::Expanded && nodes_[0].child_count > 0) {
                  for (Index c = 0; c < nodes_[0].child_count; ++c) {
                    const auto &child                    = nodes_[nodes_[0].first_child + c];
                    result_.network_priors[child.action] = child.prior;
                  }
                  if (limits_.exploration) {
                    const auto &exploration = *limits_.exploration;
                    for (Index c = 0; c < nodes_[0].child_count; ++c) {
                      auto &child = nodes_[nodes_[0].first_child + c];
                      child.prior = static_cast<float>((1 - exploration.fraction) * child.prior +
                                                       exploration.fraction * exploration.noise[child.action]);
                    }
                  }
                  if (nodes_[0].visits)
                    result_.value = nodes_[0].value_sum / static_cast<double>(nodes_[0].visits);
                }
              }

              const bool is_timed_search    = (limits_.deadline != MctsClock::time_point::max() &&
                                               limits_.simulations == std::numeric_limits<std::uint64_t>::max());
              const bool adaptive_time      = limits_.soft_deadline != MctsClock::time_point::max();
              std::uint64_t next_time_check = 256;
              auto next_stability_check     = start;
              std::chrono::milliseconds stability_interval{};
              if (adaptive_time) {
                const auto interval = std::chrono::duration_cast<std::chrono::milliseconds>(
                        (limits_.soft_deadline - start) / 8);
                stability_interval = std::clamp(interval, std::chrono::milliseconds(10), std::chrono::milliseconds(100));
              }
              Index previous_leader         = std::numeric_limits<Index>::max();
              int stable_checks             = 0;
              init_root_halving(is_timed_search);
              auto       check_early_cutoff = [&](std::uint64_t sim_count) -> bool {
                if (!is_timed_search || nodes_[0].child_count == 0)
                  return false;
                if (nodes_[0].child_count == 1 && sim_count >= 1) {
                  result_.reason = MctsStop::Deadline;
                  return true;
                }
                if (nodes_[0].proven != Proven::Unknown && sim_count >= 1) {
                  result_.reason = MctsStop::Deadline;
                  return true;
                }
                bool all_terminal = true;
                for (Index c = 0; c < nodes_[0].child_count; ++c) {
                  const auto &child = nodes_[nodes_[0].first_child + c];
                  if (child.state != State::Terminal || child.visits == 0) {
                    all_terminal = false;
                    break;
                  }
                }
                if (all_terminal) {
                  result_.reason = MctsStop::Deadline;
                  return true;
                }
                if (halving_count_ || (adaptive_time ? sim_count < next_time_check
                                                    : sim_count < 256 || (sim_count & 63) != 0))
                  return false;
                if (adaptive_time) {
                  next_time_check = sim_count + 64;
                  const auto now = MctsClock::now();
                  if (now < next_stability_check)
                    return false;
                  next_stability_check = now + stability_interval;
                }
                std::uint64_t n_best   = 0;
                std::uint64_t n_second = 0;
                double        q_best   = 0.0;
                double        q_second = 0.0;
                Index         leader   = 0;
                for (Index c = 0; c < nodes_[0].child_count; ++c) {
                  const auto  &child = nodes_[nodes_[0].first_child + c];
                  const auto   v     = child.visits;
                  const double q     = v ? child.value_sum / static_cast<double>(v) : 0.0;
                  if (v > n_best) {
                    n_second = n_best;
                    q_second = q_best;
                    n_best   = v;
                    q_best   = q;
                    leader   = nodes_[0].first_child + c;
                  } else if (v > n_second) {
                    n_second = v;
                    q_second = q;
                  }
                }
                const auto now = MctsClock::now();
                if (adaptive_time) {
                  const bool confident = n_second >= 8 && n_best >= 1.3 * n_second && q_best - q_second >= 0.05;
                  if (confident)
                    stable_checks = leader == previous_leader ? std::min(stable_checks + 1, 3) : 1;
                  else
                    stable_checks = 0;
                  previous_leader = leader;
                  if (now < limits_.soft_deadline || stable_checks < 3)
                    return false;
                  result_.reason = MctsStop::Deadline;
                  return true;
                }
                const auto elapsed      = now - start;
                const auto total_budget = limits_.deadline - start;
                if (n_best >= 4 * n_second && elapsed * 3 >= total_budget &&
                    (!limits_.q_aware_early_stop || q_best - q_second >= 0.05)) {
                  result_.reason = MctsStop::Deadline;
                  return true;
                }
                return false;
              };
              const auto report_progress = [&] {
                if (!limits_.progress || MctsClock::now() - last_progress < std::chrono::milliseconds(500))
                  return;
                collect();
                result_.elapsed_us = std::chrono::duration<double, std::micro>(MctsClock::now() - start).count();
                try {
                  limits_.progress(result_);
                } catch (...) {
                }
                last_progress = MctsClock::now();
              };

              if (limits_.batch_size > 1) {
                std::optional<BatchInference> inference;
                if (limits_.async_batch && !limits_.root_halving && !limits_.exploration)
                  inference.emplace(evaluator_);
                for (std::uint64_t i = 0; i < limits_.simulations;) {
                  const std::uint64_t rem = halving_count_ > 1 && halving_round_sims_
                                                   ? halving_round_end_ - i
                                                   : limits_.simulations - i;
                  const int           cur_batch = static_cast<int>(std::min<std::uint64_t>(limits_.batch_size, rem));
                  std::uint64_t       ran       = 0;
                  if (interrupted() || !simulate_batch(cur_batch, rem, ran, inference ? &*inference : nullptr))
                    break;
                  i += ran;
                  advance_root_halving(i);
                  report_progress();
                  if ((limits_.stop_on_proven && nodes_[0].proven != Proven::Unknown) || check_early_cutoff(i))
                    break;
                }
              } else {
                for (std::uint64_t i = 0; i < limits_.simulations; ++i) {
                  if (interrupted() || !simulate())
                    break;
                  advance_root_halving(i + 1);
                  if ((i & 127) == 127)
                    report_progress();
                  if ((limits_.stop_on_proven && nodes_[0].proven != Proven::Unknown) || check_early_cutoff(i + 1))
                    break;
                }
              }
              collect();

              if (tree_) {
                tree_->impl()->nodes               = std::move(nodes_);
                tree_->impl()->root_board          = board_;
                tree_->impl()->valid               = true;
                tree_->impl()->root_network_priors = result_.network_priors;
              } else {
                thread_local std::vector<Node> tls_back;
                tls_back = std::move(nodes_);
              }
            }
          }
        }
        result_.elapsed_us = std::chrono::duration<double, std::micro>(MctsClock::now() - start).count();
        return result_;
      }

    private:
      Board                     board_;
      Evaluator                &evaluator_;
      const MctsLimits         &limits_;
      std::stop_token           stop_;
      MctsTree                 *tree_ = nullptr;
      std::vector<Node>         nodes_;
      MctsResult                result_;
      std::vector<MctsTTEntry> *tt_      = nullptr;
      std::size_t               tt_mask_ = 0;
      std::uint16_t             tt_gen_  = 1;

      struct RootCandidate {
        Index         index;
        std::uint64_t starting_visits;
      };
      std::array<RootCandidate, kPolicySize> halving_candidates_{};
      int                                    halving_count_      = 0;
      std::uint64_t                          halving_round_sims_ = 0;
      std::uint64_t                          halving_round_end_  = 0;
      MctsClock::duration                    halving_round_time_{};
      MctsClock::time_point                  halving_round_deadline_{};

      void init_root_halving(bool timed) {
        const auto &root = nodes_[0];
        if (!limits_.root_halving || limits_.exploration || root.child_count < 2 ||
            (!timed && limits_.simulations == std::numeric_limits<std::uint64_t>::max()))
          return;
        constexpr int kMaxRootCandidates = 8;
        const int count = std::min<int>(kMaxRootCandidates, root.child_count);
        int rounds = 0;
        for (int n = count; n > 1; n = (n + 1) / 2)
          ++rounds;
        if (timed) {
          const auto now          = MctsClock::now();
          halving_round_time_     = (limits_.deadline - now) / rounds;
          halving_round_deadline_ = now + halving_round_time_;
        } else {
          halving_round_sims_ = limits_.simulations / rounds;
          if (halving_round_sims_ < static_cast<std::uint64_t>(count))
            return;
          halving_round_end_ = halving_round_sims_;
        }
        for (int i = 0; i < root.child_count; ++i) {
          const Index index = root.first_child + i;
          halving_candidates_[i] = {index, nodes_[index].visits};
        }
        std::partial_sort(halving_candidates_.begin(), halving_candidates_.begin() + count,
                          halving_candidates_.begin() + root.child_count, [&](const auto &a, const auto &b) {
                            const auto &left = nodes_[a.index];
                            const auto &right = nodes_[b.index];
                            if ((left.proven == Proven::Win) != (right.proven == Proven::Win))
                              return left.proven != Proven::Win;
                            return left.prior != right.prior ? left.prior > right.prior : a.index < b.index;
                          });
        halving_count_ = count;
      }

      bool halving_better(Index a, Index b) const noexcept {
        const auto score = [](const Node &child) {
          if (child.proven == Proven::Loss)
            return 2.0;
          if (child.proven == Proven::Win)
            return -2.0;
          if (child.proven == Proven::Draw)
            return 0.0;
          return child.visits ? child.value_sum / static_cast<double>(child.visits)
                              : -std::numeric_limits<double>::infinity();
        };
        const auto &left = nodes_[a];
        const auto &right = nodes_[b];
        const double qa = score(left);
        const double qb = score(right);
        if ((left.proven == Proven::Win) != (right.proven == Proven::Win))
          return left.proven != Proven::Win;
        if (qa != qb)
          return qa > qb;
        return left.prior != right.prior ? left.prior > right.prior : a < b;
      }

      void advance_root_halving(std::uint64_t simulations) {
        if (halving_count_ <= 1)
          return;
        if (halving_round_sims_) {
          if (simulations < halving_round_end_)
            return;
          halving_round_end_ += halving_round_sims_;
        } else {
          if (MctsClock::now() < halving_round_deadline_)
            return;
          for (int i = 0; i < halving_count_; ++i) {
            const auto &candidate = halving_candidates_[i];
            const auto &child = nodes_[candidate.index];
            if (child.proven != Proven::Win && child.visits == candidate.starting_visits)
              return;
          }
          halving_round_deadline_ += halving_round_time_;
        }

        std::sort(halving_candidates_.begin(), halving_candidates_.begin() + halving_count_,
                  [&](const auto &a, const auto &b) { return halving_better(a.index, b.index); });
        halving_count_ = (halving_count_ + 1) / 2;
        for (int i = 0; i < halving_count_; ++i)
          halving_candidates_[i].starting_visits = nodes_[halving_candidates_[i].index].visits;
      }

      void init_tt(bool keep_contents) {
        std::uint16_t *gen_ptr = nullptr;
        if (tree_) {
          tt_     = &tree_->impl()->tt;
          gen_ptr = &tree_->impl()->tt_gen;
        } else {
          thread_local std::vector<MctsTTEntry> tls_tt;
          thread_local std::uint16_t            tls_tt_gen = 0;
          tt_                                              = &tls_tt;
          gen_ptr                                          = &tls_tt_gen;
        }
        const std::size_t mib   = std::max<std::size_t>(1, limits_.tree_bytes / (1024 * 1024));
        const std::size_t slots = tt_slots_for(mib, sizeof(MctsTTEntry));
        if (tt_->size() != slots) {
          tt_->assign(slots, MctsTTEntry{});
          *gen_ptr = 1;
        } else if (!keep_contents || *gen_ptr == 0) {
          ++(*gen_ptr);
          if (*gen_ptr == 0) {
            std::fill(tt_->begin(), tt_->end(), MctsTTEntry{});
            *gen_ptr = 1;
          }
        }
        tt_gen_  = *gen_ptr;
        tt_mask_ = slots - 1;
      }

      const MctsTTEntry *probe_tt(const Board &b) const noexcept {
        if (!tt_ || tt_->empty())
          return nullptr;
        const std::uint64_t key = hash_board(b.player, b.opponent);
        const auto         &e   = (*tt_)[key & tt_mask_];
        if (e.gen == tt_gen_ && e.key == key)
          return &e;
        return nullptr;
      }

      void store_tt(const Board &b, float q_val, std::uint32_t visits, std::uint8_t best_act) noexcept {
        if (!tt_ || tt_->empty())
          return;
        const std::uint64_t key = hash_board(b.player, b.opponent);
        auto               &e   = (*tt_)[key & tt_mask_];
        if (e.gen != tt_gen_ || e.key == key || visits >= e.visits) {
          e.key         = key;
          e.q_value     = q_val;
          e.visits      = visits;
          e.best_action = best_act;
          e.gen         = tt_gen_;
        }
      }

      static Proven proven_from_value(float v) noexcept {
        return v > 0.0f ? Proven::Win : v < 0.0f ? Proven::Loss : Proven::Draw;
      }

      void update_proven(Index parent) noexcept {
        auto &node = nodes_[parent];
        if (node.state != State::Expanded || node.child_count == 0 || node.proven != Proven::Unknown)
          return;
        bool  all_solved  = true;
        bool  has_draw    = false;
        float best_win_v  = -2.0f;
        float best_loss_v = -2.0f;
        for (Index i = node.first_child; i < node.first_child + node.child_count; ++i) {
          const auto &child = nodes_[i];
          if (child.proven == Proven::Loss) {
            node.proven = Proven::Win;
            best_win_v  = std::max(best_win_v, -child.terminal_value);
          } else if (child.proven == Proven::Unknown) {
            all_solved = false;
          } else if (child.proven == Proven::Draw) {
            has_draw = true;
          } else if (child.proven == Proven::Win) {
            best_loss_v = std::max(best_loss_v, -child.terminal_value);
          }
        }
        if (node.proven == Proven::Win) {
          node.terminal_value = best_win_v > 0.0f ? best_win_v : 1.0f;
        } else if (all_solved) {
          if (has_draw) {
            node.proven         = Proven::Draw;
            node.terminal_value = 0.0f;
          } else {
            node.proven         = Proven::Loss;
            node.terminal_value = best_loss_v > -2.0f ? best_loss_v : -1.0f;
          }
        }
      }

      void update_exact_margin(Index parent) noexcept {
        auto &node = nodes_[parent];
        if (node.state != State::Expanded || node.child_count == 0 || node.exact_margin != kNoExactMargin)
          return;
        int best = std::numeric_limits<int>::min();
        for (Index i = node.first_child; i < node.first_child + node.child_count; ++i) {
          const auto cm = nodes_[i].exact_margin;
          if (cm == kNoExactMargin)
            return;
          best = std::max(best, -static_cast<int>(cm));
        }
        node.exact_margin = static_cast<std::int8_t>(best);
      }

      bool interrupted() {
        if (stop_.stop_requested()) {
          result_.reason = MctsStop::Cancelled;
          return true;
        }
        if (limits_.deadline != MctsClock::time_point::max() && MctsClock::now() >= limits_.deadline) {
          result_.reason = MctsStop::Deadline;
          return true;
        }
        return false;
      }

      bool try_solve_root_endgame(const GameStatus &status) {
        const int root_empties = 64 - board_.count();
        if (limits_.exploration || limits_.simulations == 0 || status.action_count() <= 1 ||
            root_empties > limits_.root_endgame_empties)
          return false;

        const bool is_timed     = (limits_.deadline != MctsClock::time_point::max() &&
                                   limits_.simulations == std::numeric_limits<std::uint64_t>::max());
        const auto remaining_ms = [&]() -> std::int64_t {
          if (!is_timed)
            return std::numeric_limits<std::int64_t>::max();
          const auto now = MctsClock::now();
          return now >= limits_.deadline
                         ? 0
                         : std::chrono::duration_cast<std::chrono::milliseconds>(limits_.deadline - now).count();
        };
        const std::int64_t time_left_ms = remaining_ms();
        if (root_empties > limits_.endgame_solver_empties && time_left_ms < 100)
          return false;

        const bool want_margin = (root_empties <= limits_.endgame_margin_empties) ||
                                 (root_empties <= 15 && time_left_ms >= 60) ||
                                 (root_empties == 16 && time_left_ms >= 150);

        std::array<Square, kPolicySize> priority_arr{};
        int                             priority_cnt = 0;
        if (!want_margin) {
          Evaluation out;
          evaluator_.evaluate(std::span(&board_, 1), std::span(&out, 1), stop_);
          ++result_.evaluations;
          if (interrupted())
            return true;
          validate_evaluation(out);

          std::array<Square, kPolicySize> actions{};
          std::array<float, kPolicySize>  priors{};
          for (int i = 0; i < result_.action_count; ++i)
            actions[i] = result_.actions[i].action;
          softmax_priors(std::span<const Square>(actions.data(), static_cast<std::size_t>(result_.action_count)),
                         out.logits, std::span<float>(priors.data(), static_cast<std::size_t>(result_.action_count)));

          std::array<int, kPolicySize> order_idx{};
          for (int i = 0; i < result_.action_count; ++i) {
            result_.actions[i].prior           = priors[i];
            result_.network_priors[actions[i]] = priors[i];
            order_idx[i]                       = i;
          }
          std::sort(order_idx.begin(), order_idx.begin() + result_.action_count,
                    [&](int a, int b) { return priors[a] > priors[b]; });
          for (int i = 0; i < result_.action_count; ++i)
            priority_arr[priority_cnt++] = actions[order_idx[i]];
        }

        const auto solved =
                solve_root_endgame(board_, root_empties, want_margin,
                                   std::span<const Square>(priority_arr.data(), static_cast<std::size_t>(priority_cnt)),
                                   {stop_, limits_.deadline});
        if (solved.best_move == NOMOVE)
          return false;

        result_.best_move = solved.best_move;
        result_.pv[0]     = solved.best_move;
        result_.pv_length = 1;
        if (solved.interrupted) {
          interrupted();
          return true;
        }

        const double val     = solved.exact_margin ? static_cast<double>(margin_value(solved.score))
                                                   : static_cast<double>(solved.score);
        result_.value        = val;
        result_.exact_margin = solved.exact_margin ? static_cast<std::int8_t>(solved.score) : kNoExactMargin;
        result_.simulations  = 1;
        for (int i = 0; i < result_.action_count; ++i) {
          if (result_.actions[i].action == solved.best_move) {
            result_.actions[i].visits       = 1;
            result_.actions[i].value        = val;
            result_.actions[i].exact_margin = result_.exact_margin;
            break;
          }
        }
        result_.reason = is_timed ? MctsStop::Deadline : MctsStop::SimulationLimit;
        if (tree_)
          tree_->clear();
        return true;
      }

      bool solve_endgame_leaf(Index index, const Board &board, int empties, float &value) noexcept {
        const bool want_margin = empties <= limits_.endgame_margin_empties;
        const auto score       = solve_endgame(board, empties, want_margin, {stop_, limits_.deadline});
        if (!score) {
          interrupted();
          return false;
        }
        value = want_margin ? margin_value(*score) : static_cast<float>(*score);
        if (want_margin)
          nodes_[index].exact_margin = static_cast<std::int8_t>(*score);
        nodes_[index].state          = State::Terminal;
        nodes_[index].terminal_value = value;
        nodes_[index].proven         = proven_from_value(value);
        return true;
      }

      bool expand(Index index, const Board &board, const GameStatus &status, float &value) {
        if (status.terminal()) {
          nodes_[index].state          = State::Terminal;
          nodes_[index].terminal_value = static_cast<std::int8_t>(status.value);
          nodes_[index].proven         = proven_from_value(nodes_[index].terminal_value);
          nodes_[index].exact_margin   = static_cast<std::int8_t>(popcount(board.player) - popcount(board.opponent));
          value                        = static_cast<float>(status.value);
          return true;
        }
        const int empties = 64 - board.count();
        if (index != 0 && empties <= limits_.endgame_solver_empties)
          return solve_endgame_leaf(index, board, empties, value);
        const auto count = static_cast<std::size_t>(status.action_count());
        if (count > nodes_.capacity() - nodes_.size()) {
          result_.reason = MctsStop::MemoryLimit;
          return false;
        }
        Evaluation output;
        evaluator_.evaluate(std::span(&board, 1), std::span(&output, 1), stop_);
        ++result_.evaluations;
        if (interrupted())
          return false;
        validate_evaluation(output);
        expand_node_from_eval(index, board, status, output);
        value = network_value(output);
        return true;
      }

      void expand_node_from_eval(Index index, const Board &board, const GameStatus &status, const Evaluation &output) {
        std::array<Square, kPolicySize> actions;
        int                             n     = 0;
        auto                            moves = status.moves;
        while (moves)
          actions[n++] = pop_lsb(moves);
        if (status.forced_pass)
          actions[n++] = PASS;

        auto logits = output.logits;
        if (limits_.tactical_bias && n > 1) {
          const Bitboard empty_bb = ~(board.player | board.opponent);
          for (int i = 0; i < n; ++i) {
            const Square   sq = actions[i];
            const Bitboard bb = square_bb(sq);
            if (bb & kCorners) {
              logits[sq] += 1.5f;
            } else if (bb & kXSquares) {
              const Square corner = (sq == 9 ? 0 : sq == 14 ? 7 : sq == 49 ? 56 : 63);
              if (square_bb(corner) & empty_bb)
                logits[sq] -= 2.0f;
            }
          }
        }


        std::array<float, kPolicySize> priors{};
        softmax_priors(std::span<const Square>(actions.data(), static_cast<std::size_t>(n)), logits,
                       std::span<float>(priors.data(), static_cast<std::size_t>(n)));
        const auto first = static_cast<Index>(nodes_.size());
        for (int i = 0; i < n; ++i) {
          Node child;
          child.action = static_cast<std::uint8_t>(actions[i]);
          child.prior  = priors[i];
          if (index == 0) {
            result_.network_priors[actions[i]] = child.prior;
            if (limits_.exploration) {
              const auto &exploration = *limits_.exploration;
              child.prior             = static_cast<float>((1 - exploration.fraction) * child.prior +
                                                           exploration.fraction * exploration.noise[actions[i]]);
            }
          }
          nodes_.push_back(child);
        }
        nodes_[index].first_child = first;
        nodes_[index].child_count = static_cast<std::uint8_t>(n);
        nodes_[index].state       = State::Expanded;
      }

      void backprop_path(const std::array<Index, kMctsMaxPly + 1> &path,
                         const std::array<Board, kMctsMaxPly + 1> &boards, int depth, float val) noexcept {
        for (int i = depth; i > 0; --i) {
          val        = -val;
          auto &node = nodes_[path[i]];
          ++node.visits;
          node.value_sum += val;
          update_proven(path[i]);
          update_exact_margin(path[i]);
          if (node.state == State::Expanded && node.visits >= 4 && node.child_count > 0) {
            const Index best_child = most_visited(path[i]);
            const float q_val      = static_cast<float>(node.value_sum / static_cast<double>(node.visits));
            store_tt(boards[i], q_val, static_cast<std::uint32_t>(node.visits), nodes_[best_child].action);
          }
        }
        ++nodes_[0].visits;
        nodes_[0].value_sum += val;
        update_proven(0);
        update_exact_margin(0);
        if (nodes_[0].state == State::Expanded && nodes_[0].visits >= 4 && nodes_[0].child_count > 0) {
          const Index best_child = most_visited(0);
          const float q_val      = static_cast<float>(nodes_[0].value_sum / static_cast<double>(nodes_[0].visits));
          store_tt(board_, q_val, static_cast<std::uint32_t>(nodes_[0].visits), nodes_[best_child].action);
        }
      }

      Index select(Index parent) const {
        if (parent == 0 && halving_count_) {
          Index selected = std::numeric_limits<Index>::max();
          auto fewest = std::numeric_limits<std::uint64_t>::max();
          for (int i = 0; i < halving_count_; ++i) {
            const auto &candidate = halving_candidates_[i];
            const auto &child = nodes_[candidate.index];
            const auto visits = child.visits - candidate.starting_visits;
            if (child.proven != Proven::Win && visits < fewest) {
              selected = candidate.index;
              fewest = visits;
            }
          }
          if (selected != std::numeric_limits<Index>::max())
            return selected;
        }
        const auto  &node = nodes_[parent];
        const double cpuct =
                limits_.c_puct + std::log((static_cast<double>(node.visits) + kCpuctBase + 1.0) / kCpuctBase);
        const double scale          = cpuct * std::sqrt(1.0 + static_cast<double>(node.visits));
        const double parent_q       = node.visits > 0 ? (node.value_sum / static_cast<double>(node.visits)) : 0.0;
        const double fpu_parent     = parent == 0 ? parent_q : -parent_q;
        Index        best           = node.first_child;
        double       best_score     = -std::numeric_limits<double>::infinity();
        bool         has_non_losing = false;
        for (Index i = node.first_child; i < node.first_child + node.child_count; ++i) {
          if (nodes_[i].proven != Proven::Win) {
            has_non_losing = true;
            break;
          }
        }
        for (Index i = node.first_child; i < node.first_child + node.child_count; ++i) {
          const auto &child = nodes_[i];
          if (has_non_losing && child.proven == Proven::Win)
            continue;
          double score;
          if (child.visits == 0) {
            const double fpu_q =
                    fpu_parent - limits_.fpu_reduction * std::sqrt(std::max(0.0, static_cast<double>(child.prior)));
            score = fpu_q + scale * child.prior;
          } else {
            const double inv_v1 = 1.0 / (1.0 + static_cast<double>(child.visits));
            const double q      = child.value_sum / static_cast<double>(child.visits);
            score               = q + scale * child.prior * inv_v1;
          }
          if (score > best_score) {
            best_score = score;
            best       = i;
          }
        }
        return best;
      }

      bool simulate() {
        std::array<Index, kMctsMaxPly + 1> path;
        std::array<Board, kMctsMaxPly + 1> boards;
        int                                depth = 0;
        path[0]                                  = 0;
        boards[0]                                = board_;
        Board board                              = board_;
        Index index                              = 0;
        while (nodes_[index].state == State::Expanded && (index == 0 || nodes_[index].proven == Proven::Unknown)) {
          if (depth == kMctsMaxPly)
            throw std::logic_error("MCTS exceeded Othello path bound");
          index             = select(index);
          path[++depth]     = index;
          const auto action = nodes_[index].action;
          board             = action == PASS ? board.passed() : board.play(action);
          boards[depth]     = board;
        }
        float value;
        if (nodes_[index].state == State::Terminal || nodes_[index].proven != Proven::Unknown) {
          value = nodes_[index].terminal_value;
        } else if (!expand(index, board, game_status(board), value)) {
          return false;
        }
        backprop_path(path, boards, depth, value);
        return true;
      }

      struct PendingSim {
        std::array<Index, kMctsMaxPly + 1> path;
        std::array<Board, kMctsMaxPly + 1> boards;
        int                                depth = 0;
        Board                              board;
        Index                              leaf_index = 0;
        bool                               needs_eval = false;
        int                                eval_idx   = -1;
      };

      struct Batch {
        std::array<PendingSim, 64> sims;
        std::vector<Board>         boards;
        std::vector<Evaluation>    outputs;
        std::uint64_t              ran{};
        std::size_t                reserved{};
        int                        active{};
      };

      void revert_vloss(const PendingSim &sim) noexcept {
        for (int i = sim.depth; i > 0; --i) {
          auto &node = nodes_[sim.path[i]];
          --node.visits;
          node.value_sum += 1.0;
        }
      }

      void discard_batch(const Batch &batch) noexcept {
        for (int i = 0; i < batch.active; ++i)
          revert_vloss(batch.sims[i]);
      }

      void prepare_batch(Batch &batch, int target_evals, std::uint64_t max_sims,
                         std::size_t in_flight_nodes = 0, bool probe_cache = true) {
        auto &sims        = batch.sims;
        auto &active_sims = batch.active;
        auto &sims_ran    = batch.ran;
        auto &eval_boards = batch.boards;
        active_sims    = 0;
        sims_ran       = 0;
        batch.reserved = 0;
        eval_boards.clear();
        eval_boards.reserve(static_cast<std::size_t>(target_evals));
        std::size_t pending_nodes = nodes_.size() + in_flight_nodes;

        constexpr int       kMaxQueuedSims = 64;
        const std::uint64_t sim_cap        = std::min<std::uint64_t>(
                max_sims,
                static_cast<std::uint64_t>(std::min(kMaxQueuedSims, std::max(target_evals, target_evals * 4))));

        while (sims_ran < sim_cap && active_sims < kMaxQueuedSims &&
               eval_boards.size() < static_cast<std::size_t>(target_evals)) {
          if (interrupted())
            break;
          auto &sim      = sims[active_sims];
          sim.depth      = 0;
          sim.path[0]    = 0;
          sim.boards[0]  = board_;
          sim.leaf_index = 0;
          sim.needs_eval = false;
          sim.eval_idx   = -1;
          Board board    = board_;
          Index index    = 0;

          while (nodes_[index].state == State::Expanded && (index == 0 || nodes_[index].proven == Proven::Unknown)) {
            if (sim.depth == kMctsMaxPly)
              throw std::logic_error("MCTS exceeded Othello path bound");
            index                 = select(index);
            sim.path[++sim.depth] = index;
            const auto action     = nodes_[index].action;
            board                 = action == PASS ? board.passed() : board.play(action);
            sim.boards[sim.depth] = board;

            auto &node = nodes_[index];
            ++node.visits;
            node.value_sum -= 1.0;
          }

          if (nodes_[index].state == State::Terminal || nodes_[index].proven != Proven::Unknown) {
            revert_vloss(sim);
            backprop_path(sim.path, sim.boards, sim.depth, nodes_[index].terminal_value);
            ++sims_ran;
            continue;
          }

          const int empties = 64 - board.count();
          if (index != 0 && empties <= limits_.endgame_solver_empties) {
            float      value;
            const bool solved = solve_endgame_leaf(index, board, empties, value);
            revert_vloss(sim);
            if (!solved)
              break;
            backprop_path(sim.path, sim.boards, sim.depth, value);
            ++sims_ran;
            continue;
          }

          const auto status = game_status(board);
          if (status.terminal()) {
            nodes_[index].state          = State::Terminal;
            nodes_[index].terminal_value = static_cast<std::int8_t>(status.value);
            nodes_[index].proven         = proven_from_value(nodes_[index].terminal_value);
            nodes_[index].exact_margin   = static_cast<std::int8_t>(popcount(board.player) - popcount(board.opponent));
            revert_vloss(sim);
            backprop_path(sim.path, sim.boards, sim.depth, static_cast<float>(status.value));
            ++sims_ran;
            continue;
          }

          int  existing_eval = -1;
          bool same_node     = false;
          for (int prev = 0; prev < active_sims; ++prev) {
            if (sims[prev].eval_idx >= 0 && (sims[prev].leaf_index == index || sims[prev].board == board)) {
              existing_eval = sims[prev].eval_idx;
              if (sims[prev].leaf_index == index) {
                same_node = true;
                break;
              }
            }
          }

          if (probe_cache && existing_eval < 0) {
            Evaluation cached_out;
            if (evaluator_.probe_cached(board, cached_out)) {
              const auto count = static_cast<std::size_t>(status.action_count());
              if (count > nodes_.capacity() - pending_nodes) {
                revert_vloss(sim);
                result_.reason = MctsStop::MemoryLimit;
                break;
              }
              validate_evaluation(cached_out);
              ++result_.evaluations;
              revert_vloss(sim);
              expand_node_from_eval(index, board, status, cached_out);
              pending_nodes += count;
              backprop_path(sim.path, sim.boards, sim.depth, network_value(cached_out));
              ++sims_ran;
              continue;
            }
          }

          const bool need_expand = (existing_eval < 0) || !same_node;
          if (need_expand) {
            const auto count = static_cast<std::size_t>(status.action_count());
            if (count > nodes_.capacity() - pending_nodes) {
              revert_vloss(sim);
              result_.reason = MctsStop::MemoryLimit;
              break;
            }
            pending_nodes += count;
            batch.reserved += count;
          }
          sim.board      = board;
          sim.leaf_index = index;
          if (existing_eval >= 0) {
            sim.eval_idx   = existing_eval;
            sim.needs_eval = !same_node;
          } else {
            sim.needs_eval = true;
            sim.eval_idx   = static_cast<int>(eval_boards.size());
            eval_boards.push_back(board);
          }
          ++active_sims;
          ++sims_ran;
        }
      }

      void apply_batch(Batch &batch) {
        auto &eval_outputs     = batch.outputs;
        auto &sims             = batch.sims;
        const auto active_sims = batch.active;
        for (const auto &output : eval_outputs)
          validate_evaluation(output);

        for (int s = 0; s < active_sims; ++s) {
          auto &sim = sims[s];
          revert_vloss(sim);
          const auto &out = eval_outputs[static_cast<std::size_t>(sim.eval_idx)];
          const float val = network_value(out);
          if (sim.needs_eval && nodes_[sim.leaf_index].state == State::Fresh) {
            const auto status = game_status(sim.board);
            const auto count  = static_cast<std::size_t>(status.action_count());
            if (count <= nodes_.capacity() - nodes_.size())
              expand_node_from_eval(sim.leaf_index, sim.board, status, out);
          }
          backprop_path(sim.path, sim.boards, sim.depth, val);
        }
      }

      bool evaluate_batch(Batch &batch, BatchInference *inference) {
        if (interrupted()) {
          discard_batch(batch);
          return false;
        }
        if (batch.boards.empty())
          return true;
        batch.outputs.resize(batch.boards.size());
        if (inference) {
          inference->submit(batch.boards, batch.outputs);
          inference->wait(limits_.deadline, stop_);
        } else {
          evaluator_.evaluate(batch.boards, batch.outputs, stop_);
        }
        result_.evaluations += batch.boards.size();
        if (interrupted()) {
          discard_batch(batch);
          return false;
        }
        apply_batch(batch);
        return true;
      }

      bool simulate_batch(int target_evals, std::uint64_t max_sims, std::uint64_t &ran, BatchInference *inference) {
        thread_local Batch current;
        prepare_batch(current, target_evals, max_sims);
        ran = current.ran;
        if (interrupted() || !inference || current.boards.empty() || ran == max_sims ||
            result_.reason == MctsStop::MemoryLimit)
          return evaluate_batch(current, inference) && ran != 0 && result_.reason != MctsStop::MemoryLimit;

        thread_local Batch next;
        current.outputs.resize(current.boards.size());
        inference->submit(current.boards, current.outputs);
        // The evaluator owns the cache until it finishes this batch.
        const auto previous_reason = result_.reason;
        prepare_batch(next, target_evals, max_sims - ran, current.reserved, false);
        if (result_.reason == MctsStop::MemoryLimit)
          result_.reason = previous_reason;
        inference->wait(limits_.deadline, stop_);
        result_.evaluations += current.boards.size();
        if (interrupted()) {
          discard_batch(next);
          discard_batch(current);
          return false;
        }
        apply_batch(current);
        if (limits_.stop_on_proven && nodes_[0].proven != Proven::Unknown) {
          discard_batch(next);
          return false;
        }
        ran += next.ran;
        return evaluate_batch(next, inference) && result_.reason != MctsStop::MemoryLimit;
      }

      Index most_visited(Index parent) const {
        const auto &node = nodes_[parent];
        Index       best = node.first_child;
        for (Index i = node.first_child + 1; i < node.first_child + node.child_count; ++i) {
          if (nodes_[i].visits > nodes_[best].visits ||
              (nodes_[i].visits == nodes_[best].visits && nodes_[i].prior > nodes_[best].prior))
            best = i;
        }
        return best;
      }

      void collect() {
        result_.nodes        = nodes_.size();
        result_.simulations  = nodes_[0].visits;
        result_.pv_length    = 0;
        result_.exact_margin = nodes_[0].exact_margin;
        if (nodes_[0].visits)
          result_.value = nodes_[0].value_sum / static_cast<double>(nodes_[0].visits);
        if (nodes_[0].state != State::Expanded)
          return;
        for (int i = 0; i < result_.action_count; ++i) {
          const auto       &child       = nodes_[nodes_[0].first_child + i];
          const std::int8_t child_exact = (child.exact_margin == kNoExactMargin)
                                                  ? kNoExactMargin
                                                  : static_cast<std::int8_t>(-child.exact_margin);
          result_.actions[i] = {child.action, child.prior, child.visits,
                                child.visits ? child.value_sum / static_cast<double>(child.visits) : 0, child_exact};
        }
        bool all_root_terminal = nodes_[0].child_count > 0;
        for (Index c = 0; c < nodes_[0].child_count; ++c) {
          const auto &child = nodes_[nodes_[0].first_child + c];
          if (child.state != State::Terminal || child.visits == 0) {
            all_root_terminal = false;
            break;
          }
        }
        auto best_root_child   = most_visited(0);
        if (halving_count_) {
          best_root_child = halving_candidates_[0].index;
          for (int i = 1; i < halving_count_; ++i) {
            const Index index = halving_candidates_[i].index;
            if (halving_better(index, best_root_child))
              best_root_child = index;
          }
          if (nodes_[best_root_child].proven == Proven::Win) {
            const auto &root = nodes_[0];
            for (Index index = root.first_child; index < root.first_child + root.child_count; ++index) {
              if (halving_better(index, best_root_child))
                best_root_child = index;
            }
          }
        }
        auto pick_proven_child = [&](Proven child_proven) {
          double best_v = -2.0;
          for (Index i = nodes_[0].first_child; i < nodes_[0].first_child + nodes_[0].child_count; ++i) {
            const auto &c = nodes_[i];
            if (c.proven == child_proven) {
              const double v = -static_cast<double>(c.terminal_value);
              if (v > best_v + 1e-9 || (std::abs(v - best_v) <= 1e-9 && (c.visits > nodes_[best_root_child].visits ||
                                                                         (c.visits == nodes_[best_root_child].visits &&
                                                                          c.prior > nodes_[best_root_child].prior)))) {
                best_root_child = i;
                best_v          = v;
              }
            }
          }
        };
        if (nodes_[0].proven == Proven::Win) {
          pick_proven_child(Proven::Loss);
        } else if (nodes_[0].proven == Proven::Draw) {
          pick_proven_child(Proven::Draw);
        } else if (nodes_[0].proven == Proven::Loss) {
          pick_proven_child(Proven::Win);
        } else if (all_root_terminal) {
          best_root_child = nodes_[0].first_child;
          double best_q   = nodes_[best_root_child].value_sum / static_cast<double>(nodes_[best_root_child].visits);
          for (Index i = nodes_[0].first_child + 1; i < nodes_[0].first_child + nodes_[0].child_count; ++i) {
            const auto  &c = nodes_[i];
            const double q = c.value_sum / static_cast<double>(c.visits);
            if (q > best_q + 1e-9 || (std::abs(q - best_q) <= 1e-9 && (c.visits > nodes_[best_root_child].visits ||
                                                                       (c.visits == nodes_[best_root_child].visits &&
                                                                        c.prior > nodes_[best_root_child].prior)))) {
              best_root_child = i;
              best_q          = q;
            }
          }
        }
        result_.best_move               = nodes_[best_root_child].action;
        Index index                     = best_root_child;
        result_.pv[result_.pv_length++] = nodes_[index].action;
        while (nodes_[index].state == State::Expanded && result_.pv_length < kMctsMaxPly && nodes_[index].visits) {
          index                           = most_visited(index);
          result_.pv[result_.pv_length++] = nodes_[index].action;
          if (!nodes_[index].visits)
            break;
        }
      }
    };
  } // namespace

  std::size_t mcts_max_expansion_bytes() noexcept { return sizeof(Node) * kPolicySize; }

  MctsResult mcts_search(const Board &board, Rule rule, Evaluator &evaluator, const MctsLimits &limits,
                         std::stop_token stop, MctsTree *tree) {
    if (rule != Rule::Othello || (board.player & board.opponent) || !std::isfinite(limits.c_puct) ||
        limits.c_puct < 0 || limits.c_puct > 1e6 || limits.endgame_solver_empties < 0 ||
        limits.endgame_solver_empties > 64 || limits.endgame_margin_empties < 0 || limits.endgame_margin_empties > 64 ||
        limits.root_endgame_empties < 0 || limits.root_endgame_empties > 64 || limits.batch_size < 1 ||
        limits.batch_size > 64)
      throw std::invalid_argument("MCTS requires Othello, disjoint discs, valid endgame empties, batch_size in [1, 64] "
                                  "and c_puct in [0, 1000000]");
    if (limits.exploration) {
      const auto &e      = *limits.exploration;
      const auto  status = game_status(board);
      double      total  = 0;
      if (!std::isfinite(e.fraction) || e.fraction < 0 || e.fraction > 1)
        throw std::invalid_argument("root noise fraction must be in [0,1]");
      for (int a = 0; a < kPolicySize; ++a) {
        if (!std::isfinite(e.noise[a]) || e.noise[a] < 0 || (!status.legal(a) && e.noise[a] != 0))
          throw std::invalid_argument("root noise must be finite and legal");
        total += e.noise[a];
      }
      if (!status.terminal() && std::abs(total - 1) > 1e-5)
        throw std::invalid_argument("root noise must sum to one");
    }
    return Search(board, evaluator, limits, stop, tree).run();
  }

} // namespace islay
