#include "selfplay.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <istream>
#include <limits>
#include <ostream>
#include <sstream>
#include <stdexcept>

#include "endgame.hpp"
#include "game.hpp"
#include "hash.hpp"

namespace islay {
  namespace {
    std::uint64_t mix(std::uint64_t x) {
      x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
      x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
      return x ^ (x >> 31);
    }

    class Random {
    public:
      explicit Random(std::uint64_t seed) : state_(seed) {}
      double uniform() { return ((next() >> 12) + 0.5) * 0x1.0p-52; }
      double gamma(double shape) {
        if (shape < 1)
          return gamma(shape + 1) * std::pow(uniform(), 1 / shape);
        const double d = shape - 1.0 / 3, c = 1 / std::sqrt(9 * d);
        for (;;) {
          const double x = std::sqrt(-2 * std::log(uniform())) * std::cos(6.2831853071795864769 * uniform());
          double       v = 1 + c * x;
          if (v <= 0)
            continue;
          v              = v * v * v;
          const double u = uniform();
          if (u < 1 - 0.0331 * x * x * x * x || std::log(u) < 0.5 * x * x + d * (1 - v + std::log(v)))
            return d * v;
        }
      }

    private:
      std::uint64_t state_;
      std::uint64_t next() { return mix(state_ += 0x9e3779b97f4a7c15ULL); }
    };

    void check_config(const SelfplayConfig &c) {
      if (!c.simulations || c.simulations > 1000000 || c.batch_size < 1 || c.batch_size > 64 || c.tree_bytes < 4096 ||
          !std::isfinite(c.epsilon) || c.epsilon < 0 || c.epsilon > 1 || !std::isfinite(c.alpha) || c.alpha < 0.01 ||
          c.alpha > 100 || c.temperature_plies > 128 || c.fast_simulations > c.simulations ||
          c.adjudicate_empties > 18 || !std::isfinite(c.full_search_prob) || c.full_search_prob <= 0.0 ||
          c.full_search_prob > 1.0)
        throw std::invalid_argument("invalid self-play config");
    }

    std::int8_t encode_margin_target(int margin) {
      return static_cast<std::int8_t>(std::lround(std::tanh(static_cast<double>(margin) / 15.0) * 127.0));
    }

    template<class T>
    void put_le(std::uint8_t *&dst, T value) noexcept {
      for (std::size_t i = 0; i < sizeof(T); ++i)
        *dst++ = static_cast<std::uint8_t>((value >> (8 * i)) & 0xFFu);
    }

    template<class T>
    T get_le(const std::uint8_t *&src) noexcept {
      T result = 0;
      for (std::size_t i = 0; i < sizeof(T); ++i)
        result |= static_cast<T>(*src++) << (8 * i);
      return result;
    }

    void decode_replay_record(const std::uint8_t *src, ReplayRecord &r) {
      r.game_id        = get_le<std::uint64_t>(src);
      r.board.player   = get_le<std::uint64_t>(src);
      r.board.opponent = get_le<std::uint64_t>(src);
      r.legal          = get_le<std::uint64_t>(src);
      for (auto &v: r.visits)
        v = get_le<std::uint32_t>(src);
      for (auto &p: r.priors)
        p = std::bit_cast<float>(get_le<std::uint32_t>(src));
      r.ply          = get_le<std::uint16_t>(src);
      r.action       = *src++;
      r.stm          = *src++;
      r.outcome      = std::bit_cast<std::int8_t>(*src++);
      r.temperature  = *src++;
      r.pass         = *src++;
      r.value_format = *src++;
      if (r.value_format > 2 || (r.value_format == 0 && std::abs(static_cast<int>(r.outcome)) > 1) ||
          (r.value_format >= 1 && r.outcome == std::numeric_limits<std::int8_t>::min()))
        throw std::runtime_error("unknown replay flags");
    }
    std::size_t map_bucket(std::uint64_t hash, std::size_t buckets) noexcept {
#if defined(__SIZEOF_INT128__)
      return static_cast<std::size_t>((static_cast<unsigned __int128>(hash) * buckets) >> 64);
#else
      return static_cast<std::size_t>(hash % buckets);
#endif
    }

    void validate_eval_output(const Evaluation &value) {
      if (!std::isfinite(value.value) || std::abs(value.value) > 1 || !std::isfinite(value.margin) ||
          std::abs(value.margin) > 1 ||
          !std::all_of(value.logits.begin(), value.logits.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("invalid cached neural output");
    }

    void pack_eval_entry(const Board &canon, const Evaluation &ev, CompactEvalEntry &entry) noexcept {
      entry.board   = canon;
      entry.value   = ev.value;
      entry.margin  = ev.margin;
      entry.valid   = true;
      float max_abs = 0.0f;
      for (float x: ev.logits)
        max_abs = std::max(max_abs, std::abs(x));
      if (max_abs <= 0.0f) {
        entry.logit_scale = 0.0f;
        entry.logits.fill(0);
        return;
      }
      entry.logit_scale = max_abs / 32767.0f;
      const float inv   = 32767.0f / max_abs;
      for (int a = 0; a < kPolicySize; ++a) {
        const long q    = std::lround(static_cast<double>(ev.logits[a]) * inv);
        entry.logits[a] = static_cast<std::int16_t>(std::clamp<long>(q, -32767, 32767));
      }
    }

    void unpack_eval_entry(const CompactEvalEntry &entry, int sym, Evaluation &out) noexcept {
      out.value  = entry.value;
      out.margin = entry.margin;
      if (entry.logit_scale == 0.0f) {
        out.logits.fill(0.0f);
      } else if (sym == 0) {
        for (int a = 0; a < kPolicySize; ++a)
          out.logits[a] = static_cast<float>(entry.logits[a]) * entry.logit_scale;
      } else {
        for (int a = 0; a < kPolicySize; ++a)
          out.logits[a] = static_cast<float>(entry.logits[symmetry_action(a, sym)]) * entry.logit_scale;
      }
    }

    void rotate_eval(const Evaluation &ev, int sym, Evaluation &out) noexcept {
      out.value  = ev.value;
      out.margin = ev.margin;
      if (sym == 0) {
        out.logits = ev.logits;
      } else {
        for (int a = 0; a < kPolicySize; ++a)
          out.logits[a] = ev.logits[symmetry_action(a, sym)];
      }
    }
  } // namespace

  CachedEvaluator::CachedEvaluator(Evaluator &backend, std::size_t bytes) : backend_(backend) {
    const auto count = bytes / sizeof(CompactEvalEntry);
    if (count == 1) {
      entries_.resize(1);
    } else if (count >= 2) {
      const auto slots = count & ~std::size_t{1};
      entries_.resize(slots);
      pairs_ = slots / 2;
    }
  }

  std::size_t CachedEvaluator::bytes() const noexcept { return entries_.size() * sizeof(CompactEvalEntry); }

  bool CachedEvaluator::lookup_canon(const Board &canon, int sym, Evaluation &out) const noexcept {
    if (entries_.empty())
      return false;
    if (entries_.size() == 1) {
      if (entries_[0].valid && entries_[0].board == canon) {
        unpack_eval_entry(entries_[0], sym, out);
        return true;
      }
      return false;
    }
    const std::uint64_t key  = hash_board(canon.player, canon.opponent);
    const std::size_t   base = map_bucket(key, pairs_) * 2;
    for (std::size_t slot = 0; slot < 2; ++slot) {
      const auto &e = entries_[base + slot];
      if (e.valid && e.board == canon) {
        unpack_eval_entry(e, sym, out);
        return true;
      }
    }
    return false;
  }

  void CachedEvaluator::store_canon(const Board &canon, const Evaluation &out) noexcept {
    if (entries_.empty())
      return;
    if (entries_.size() == 1) {
      pack_eval_entry(canon, out, entries_[0]);
      return;
    }
    const std::uint64_t key  = hash_board(canon.player, canon.opponent);
    const std::size_t   base = map_bucket(key, pairs_) * 2;
    auto               &e0   = entries_[base];
    auto               &e1   = entries_[base + 1];
    if (!e0.valid || e0.board == canon) {
      pack_eval_entry(canon, out, e0);
    } else if (!e1.valid || e1.board == canon) {
      pack_eval_entry(canon, out, e1);
    } else {
      pack_eval_entry(canon, out, entries_[base + (misses & 1)]);
    }
  }

  bool CachedEvaluator::probe_cached(const Board &board, Evaluation &output) {
    if (entries_.empty())
      return false;
    const auto [canon, sym] = board.canonical_symmetry();
    if (lookup_canon(canon, sym, output)) {
      ++hits;
      return true;
    }
    return false;
  }

  void CachedEvaluator::evaluate(std::span<const Board> boards, std::span<Evaluation> outputs, std::stop_token stop) {
    if (boards.size() != outputs.size())
      throw std::invalid_argument("cache batch mismatch");
    struct Miss {
      std::size_t output_index;
      int         symmetry;
    };
    thread_local std::vector<Board>      miss_boards;
    thread_local std::vector<Miss>       misses;
    thread_local std::vector<Evaluation> miss_outputs;
    miss_boards.clear();
    misses.clear();
    miss_outputs.clear();
    miss_boards.reserve(boards.size());
    misses.reserve(boards.size());
    for (std::size_t i = 0; i < boards.size() && !stop.stop_requested(); ++i) {
      const auto [canon, sym] = boards[i].canonical_symmetry();
      if (lookup_canon(canon, sym, outputs[i])) {
        ++hits;
      } else {
        miss_boards.push_back(canon);
        misses.push_back({i, sym});
      }
    }
    if (miss_boards.empty() || stop.stop_requested())
      return;
    miss_outputs.resize(miss_boards.size());
    backend_.evaluate(miss_boards, miss_outputs, stop);
    if (stop.stop_requested())
      return;
    for (std::size_t i = 0; i < misses.size(); ++i) {
      const auto &miss  = misses[i];
      auto       &value = miss_outputs[i];
      validate_eval_output(value);
      ++this->misses;
      store_canon(miss_boards[i], value);
      rotate_eval(value, miss.symmetry, outputs[miss.output_index]);
    }
  }

  SharedEvalCache::SharedEvalCache(std::size_t bytes) {
    const auto count = bytes / sizeof(CompactEvalEntry);
    if (count == 1) {
      entries_.resize(1);
    } else if (count >= 2) {
      const auto slots = count & ~std::size_t{1};
      entries_.resize(slots);
      pairs_ = slots / 2;
    }
  }

  std::size_t SharedEvalCache::bytes() const noexcept { return entries_.size() * sizeof(CompactEvalEntry); }

  bool SharedEvalCache::lookup_rotated(const Board &canon, int sym, Evaluation &out) const {
    if (entries_.empty())
      return false;
    if (entries_.size() == 1) {
      const std::lock_guard lock(mutexes_[0]);
      if (entries_[0].valid && entries_[0].board == canon) {
        unpack_eval_entry(entries_[0], sym, out);
        return true;
      }
      return false;
    }
    const std::uint64_t   key   = hash_board(canon.player, canon.opponent);
    const std::size_t     pair  = map_bucket(key, pairs_);
    const std::size_t     base  = pair * 2;
    const std::size_t     shard = pair & (kShards - 1);
    const std::lock_guard lock(mutexes_[shard]);
    for (std::size_t slot = 0; slot < 2; ++slot) {
      const auto &e = entries_[base + slot];
      if (e.valid && e.board == canon) {
        unpack_eval_entry(e, sym, out);
        return true;
      }
    }
    return false;
  }

  bool SharedEvalCache::lookup(const Board &canon, Evaluation &out) const { return lookup_rotated(canon, 0, out); }

  void SharedEvalCache::insert(const Board &canon, const Evaluation &out) {
    if (entries_.empty())
      return;
    if (entries_.size() == 1) {
      const std::lock_guard lock(mutexes_[0]);
      pack_eval_entry(canon, out, entries_[0]);
      return;
    }
    const std::uint64_t   key   = hash_board(canon.player, canon.opponent);
    const std::size_t     pair  = map_bucket(key, pairs_);
    const std::size_t     base  = pair * 2;
    const std::size_t     shard = pair & (kShards - 1);
    const std::lock_guard lock(mutexes_[shard]);
    auto                 &e0 = entries_[base];
    auto                 &e1 = entries_[base + 1];
    if (!e0.valid || e0.board == canon) {
      pack_eval_entry(canon, out, e0);
    } else if (!e1.valid || e1.board == canon) {
      pack_eval_entry(canon, out, e1);
    } else {
      pack_eval_entry(canon, out, entries_[base + (key & 1)]);
    }
  }

  bool SharedCachedEvaluator::probe_cached(const Board &board, Evaluation &output) {
    const auto [canon, sym] = board.canonical_symmetry();
    if (cache_.lookup_rotated(canon, sym, output)) {
      cache_.hits.fetch_add(1, std::memory_order_relaxed);
      return true;
    }
    return false;
  }

  void SharedCachedEvaluator::evaluate(std::span<const Board> boards, std::span<Evaluation> outputs,
                                       std::stop_token stop) {
    if (boards.size() != outputs.size())
      throw std::invalid_argument("cache batch mismatch");
    struct Miss {
      std::size_t output_index;
      int         symmetry;
    };
    thread_local std::vector<Board>      miss_boards;
    thread_local std::vector<Miss>       misses;
    thread_local std::vector<Evaluation> miss_outputs;
    miss_boards.clear();
    misses.clear();
    miss_outputs.clear();
    miss_boards.reserve(boards.size());
    misses.reserve(boards.size());
    std::uint64_t local_hits = 0;
    for (std::size_t i = 0; i < boards.size() && !stop.stop_requested(); ++i) {
      const auto [canon, sym] = boards[i].canonical_symmetry();
      if (cache_.lookup_rotated(canon, sym, outputs[i])) {
        ++local_hits;
      } else {
        miss_boards.push_back(canon);
        misses.push_back({i, sym});
      }
    }
    if (local_hits)
      cache_.hits.fetch_add(local_hits, std::memory_order_relaxed);
    if (miss_boards.empty() || stop.stop_requested())
      return;
    miss_outputs.resize(miss_boards.size());
    backend_.evaluate(miss_boards, miss_outputs, stop);
    if (stop.stop_requested())
      return;
    for (std::size_t i = 0; i < misses.size(); ++i) {
      const auto &miss  = misses[i];
      auto       &value = miss_outputs[i];
      validate_eval_output(value);
      cache_.insert(miss_boards[i], value);
      rotate_eval(value, miss.symmetry, outputs[miss.output_index]);
    }
    cache_.misses.fetch_add(misses.size(), std::memory_order_relaxed);
  }

  std::uint64_t selfplay_seed(std::uint64_t master, std::uint64_t game_id) noexcept {
    return mix(master ^ mix(game_id + 0x9e3779b97f4a7c15ULL));
  }

  std::vector<ReplayRecord> selfplay_game(std::uint64_t id, Evaluator &evaluator, const SelfplayConfig &config) {
    return selfplay_game(id, evaluator, config, Board::start(), 0, 0);
  }

  std::vector<ReplayRecord> selfplay_game(std::uint64_t id, Evaluator &evaluator, const SelfplayConfig &config,
                                          Board initial_board, std::uint8_t initial_stm, std::uint16_t initial_ply) {
    check_config(config);
    if ((initial_board.player & initial_board.opponent) || initial_stm > 1 || game_status(initial_board).terminal())
      throw std::invalid_argument("invalid self-play starting position");
    Random                    rng(selfplay_seed(config.seed, id));
    Board                     board = initial_board;
    MctsTree                  tree;
    std::vector<ReplayRecord> records;
    records.reserve(64);
    while (!game_status(board).terminal()) {
      const int empties = 64 - board.count();
      if (config.adjudicate_empties > 0 && empties <= config.adjudicate_empties && !records.empty())
        break;
      if (records.size() >= kMctsMaxPly)
        throw std::runtime_error("self-play exceeded Othello ply bound");
      const auto status      = game_status(board);
      const auto current_ply = static_cast<std::uint16_t>(initial_ply + records.size());
      const bool is_opening  = (current_ply < config.opening_plies);

      const bool use_fast = (config.fast_simulations > 0 && !is_opening && rng.uniform() >= config.full_search_prob);
      const std::uint32_t move_sims = use_fast ? config.fast_simulations : config.simulations;

      ReplayRecord r;
      r.game_id      = id;
      r.board        = board;
      r.legal        = status.moves;
      r.pass         = status.forced_pass;
      r.ply          = current_ply;
      r.stm          = static_cast<std::uint8_t>((initial_stm + records.size()) & 1u);
      r.temperature  = r.ply < config.temperature_plies;
      r.value_format = use_fast ? 2 : 1;

      if (status.action_count() == 1) {
        const Square only_move = status.forced_pass ? PASS : lsb(status.moves);
        r.priors[only_move]    = 1.0f;
        r.visits[only_move]    = move_sims;
        r.action               = only_move;
        if (!try_play(board, r.action, board))
          throw std::logic_error("self-play selected illegal forced action");
        records.push_back(r);
        continue;
      }

      RootExploration exploration;
      exploration.fraction                  = is_opening ? std::max(config.epsilon, 0.5) : config.epsilon;
      double                          total = 0;
      std::array<double, kPolicySize> noise{};
      for (int a = 0; a < kPolicySize; ++a) {
        if (status.legal(a)) {
          noise[a] = rng.gamma(config.alpha);
          total += noise[a];
        }
      }
      if (!std::isfinite(total) || total <= 0)
        throw std::runtime_error("invalid Dirichlet draw");
      for (int a = 0; a < kPolicySize; ++a)
        exploration.noise[a] = static_cast<float>(noise[a] / total);

      const std::uint64_t reused = tree.subtree_visits(board);
      MctsLimits          limits;
      limits.simulations    = (reused < move_sims) ? (move_sims - reused) : 0;
      limits.batch_size     = config.batch_size;
      limits.tree_bytes     = config.tree_bytes;
      limits.exploration    = &exploration;
      limits.c_puct         = is_opening ? 2.5 : 1.5;
      limits.stop_on_proven = true;
      const auto result     = mcts_search(board, Rule::Othello, evaluator, limits, {}, &tree);
      if (result.reason == MctsStop::MemoryLimit)
        throw std::runtime_error("self-play tree budget exhausted at game " + std::to_string(id) + ", ply " +
                                 std::to_string(current_ply) + " with " + std::to_string(result.nodes) +
                                 " nodes; increase the tree budget");
      if (result.reason != MctsStop::SimulationLimit)
        throw std::runtime_error("incomplete self-play search");
      r.priors = result.network_priors;

      std::array<double, kPolicySize> target_w{};
      double                          sum_w = 0.0;
      for (int i = 0; i < result.action_count; ++i) {
        const auto a = result.actions[i].action;
        target_w[a]  = static_cast<double>(result.actions[i].visits);
        sum_w += target_w[a];
      }
      if (config.prune_policy && !is_opening && result.action_count > 1 && result.simulations > 0) {
        int best_i = 0;
        for (int i = 1; i < result.action_count; ++i) {
          if (result.actions[i].action == result.best_move) {
            best_i = i;
            break;
          }
        }
        const double total_n    = static_cast<double>(result.simulations);
        const double cpuct      = limits.c_puct + std::log((total_n + 19652.0 + 1.0) / 19652.0);
        const double puct_k     = cpuct * std::sqrt(1.0 + total_n);
        const auto  &best       = result.actions[best_i];
        const double u_best     = best.value + puct_k * static_cast<double>(result.network_priors[best.action]) /
                                                       (1.0 + static_cast<double>(best.visits));
        double       pruned_sum = 0.0;
        for (int i = 0; i < result.action_count; ++i) {
          const auto a = result.actions[i].action;
          if (i != best_i && result.actions[i].visits > 0) {
            const double gap = u_best - result.actions[i].value;
            if (gap > 1e-6) {
              const double n_clean = puct_k * static_cast<double>(result.network_priors[a]) / gap - 1.0;
              target_w[a] = std::clamp(std::floor(n_clean + 0.5), 0.0, static_cast<double>(result.actions[i].visits));
            }
          }
          pruned_sum += target_w[a];
        }
        if (pruned_sum > 0.0)
          sum_w = pruned_sum;
      }

      if (sum_w > 0.0) {
        std::uint64_t assigned = 0;
        const double  scale    = static_cast<double>(move_sims) / sum_w;
        for (int i = 0; i < result.action_count; ++i) {
          const auto act = result.actions[i].action;
          const auto v   = static_cast<std::uint32_t>(target_w[act] * scale);
          r.visits[act]  = v;
          assigned += v;
        }
        if (assigned < move_sims)
          r.visits[result.best_move] += static_cast<std::uint32_t>(move_sims - assigned);
      } else {
        r.visits[result.best_move] = move_sims;
      }
      if (r.temperature) {
        if (is_opening && current_ply == 0) {
          std::array<int, 4> visited_moves{};
          int                cnt = 0;
          for (int a = 0; a < kPolicySize; ++a) {
            if (r.visits[a] > 0)
              visited_moves[cnt++] = a;
          }
          if (cnt > 0) {
            const int idx = static_cast<int>(rng.uniform() * cnt);
            r.action      = visited_moves[std::min(idx, cnt - 1)];
          } else {
            r.action = std::max_element(r.visits.begin(), r.visits.end()) - r.visits.begin();
          }
        } else if (is_opening) {
          std::array<double, kPolicySize> weights{};
          double                          weight_sum = 0.0;
          for (int a = 0; a < kPolicySize; ++a) {
            if (r.visits[a] > 0) {
              weights[a] = std::pow(static_cast<double>(r.visits[a]), 0.8);
              weight_sum += weights[a];
            }
          }
          if (weight_sum > 0.0) {
            const double ticket     = rng.uniform() * weight_sum;
            double       cumulative = 0.0;
            for (int a = 0; a < kPolicySize; ++a) {
              if (weights[a] > 0.0) {
                cumulative += weights[a];
                if (ticket <= cumulative) {
                  r.action = a;
                  break;
                }
              }
            }
          } else {
            r.action = std::max_element(r.visits.begin(), r.visits.end()) - r.visits.begin();
          }
        } else {
          const auto    ticket     = static_cast<std::uint64_t>(rng.uniform() * move_sims);
          std::uint64_t cumulative = 0;
          for (int a = 0; a < kPolicySize; ++a) {
            cumulative += r.visits[a];
            if (ticket < cumulative) {
              r.action = a;
              break;
            }
          }
        }
      } else {
        r.action = std::max_element(r.visits.begin(), r.visits.end()) - r.visits.begin();
      }
      if (!try_play(board, r.action, board))
        throw std::logic_error("self-play selected illegal action");
      records.push_back(r);
    }
    const int empties          = 64 - board.count();
    const int final_margin     = game_status(board).terminal() ? (popcount(board.player) - popcount(board.opponent))
                                                               : solve_exact_margin(board, empties);
    const std::uint8_t end_stm = static_cast<std::uint8_t>((initial_stm + records.size()) & 1u);
    const int          black_margin = end_stm ? -final_margin : final_margin;
    for (auto &r: records) {
      const int mover_margin = r.stm ? -black_margin : black_margin;
      r.outcome              = encode_margin_target(mover_margin);
    }
    validate_replay_game(records, config);
    return records;
  }

  bool validate_replay_game_prefix(std::span<const ReplayRecord> records) {
    if (records.empty() || records.size() > kMctsMaxPly)
      throw std::runtime_error("invalid replay game length");
    Board               board = records[0].board;
    const std::uint16_t ply0  = records[0].ply;
    const std::uint8_t  stm0  = records[0].stm;
    if ((board.player & board.opponent) || !(board.player | board.opponent) || stm0 > 1 ||
        (board == Board::start() && (ply0 != 0 || stm0 != 0)))
      throw std::runtime_error("invalid replay starting state");
    bool seen_cold = false;
    for (std::size_t i = 0; i < records.size(); ++i) {
      const auto &r      = records[i];
      const auto  status = game_status(board);
      if (r.game_id != records[0].game_id || r.ply != ply0 + i || r.stm != ((stm0 + i) & 1u) || r.board != board ||
          r.legal != status.moves || r.pass != status.forced_pass || r.temperature > 1 ||
          (seen_cold && r.temperature != 0) || status.terminal() || !status.legal(r.action))
        throw std::runtime_error("replay board/action/header mismatch");
      if (r.temperature == 0)
        seen_cold = true;
      std::uint64_t visits = 0;
      double        priors = 0;
      for (int a = 0; a < kPolicySize; ++a) {
        if (!std::isfinite(r.priors[a]) || r.priors[a] < 0 || r.priors[a] > 1 ||
            (!status.legal(a) && (r.visits[a] || r.priors[a] != 0)))
          throw std::runtime_error("replay illegal visits/prior");
        visits += r.visits[a];
        priors += r.priors[a];
      }
      if (visits == 0 || std::abs(priors - 1) > 1e-5 || !r.visits[r.action] ||
          (!r.temperature && r.action != std::max_element(r.visits.begin(), r.visits.end()) - r.visits.begin()))
        throw std::runtime_error("replay visits/target mismatch");
      if (r.value_format > 2 || (r.value_format == 0 && std::abs(static_cast<int>(r.outcome)) > 1) ||
          (r.value_format >= 1 && r.outcome == std::numeric_limits<std::int8_t>::min()))
        throw std::runtime_error("replay has unknown value target format");
      if (!try_play(board, r.action, board))
        throw std::runtime_error("replay illegal transition");
    }
    const auto status  = game_status(board);
    const int  empties = 64 - board.count();
    int        final_margin;
    int        final_outcome;
    if (status.terminal()) {
      final_margin  = popcount(board.player) - popcount(board.opponent);
      final_outcome = status.value;
    } else if (empties <= 18) {
      final_margin  = solve_exact_margin(board, empties);
      final_outcome = (final_margin > 0) - (final_margin < 0);
    } else {
      return false;
    }
    const std::uint8_t end_stm       = static_cast<std::uint8_t>((stm0 + records.size()) & 1u);
    const int          black_margin  = end_stm ? -final_margin : final_margin;
    const int          black_outcome = end_stm ? -final_outcome : final_outcome;
    for (const auto &r: records) {
      const int  mover_outcome = r.stm ? -black_outcome : black_outcome;
      const int  mover_margin  = r.stm ? -black_margin : black_margin;
      const auto expected      = r.value_format == 0 ? mover_outcome : encode_margin_target(mover_margin);
      if (r.outcome != expected) {
        if (!status.terminal())
          return false;
        throw std::runtime_error("replay outcome perspective mismatch");
      }
    }
    return true;
  }

  void validate_replay_game(std::span<const ReplayRecord> records, const SelfplayConfig &config) {
    check_config(config);
    if (!validate_replay_game_prefix(records))
      throw std::runtime_error("truncated game is not training data");
    for (std::size_t i = 0; i < records.size(); ++i) {
      const auto   &r      = records[i];
      std::uint64_t visits = 0;
      for (int a = 0; a < kPolicySize; ++a)
        visits += r.visits[a];
      const bool valid_visits =
              (visits == config.simulations) || (config.fast_simulations > 0 && visits == config.fast_simulations);
      if (r.temperature != (r.ply < config.temperature_plies) || !valid_visits)
        throw std::runtime_error("replay visits/target mismatch");
    }
  }

  float replay_margin_target(const ReplayRecord &record) noexcept {
    if (record.value_format == 1 || record.value_format == 2)
      return static_cast<float>(record.outcome) / 127.0f;
    if (record.value_format == 0)
      return static_cast<float>(record.outcome);
    return std::numeric_limits<float>::quiet_NaN();
  }

  float replay_wdl_target(const ReplayRecord &record) noexcept {
    const float margin = replay_margin_target(record);
    if (!std::isfinite(margin))
      return margin;
    return (margin > 0) - (margin < 0);
  }

  void write_replay_record(std::ostream &out, const ReplayRecord &r) {
    std::array<std::uint8_t, kReplayRecordBytes> raw;
    std::uint8_t                                *dst = raw.data();
    put_le(dst, r.game_id);
    put_le(dst, r.board.player);
    put_le(dst, r.board.opponent);
    put_le(dst, r.legal);
    for (auto v: r.visits)
      put_le(dst, v);
    for (auto p: r.priors)
      put_le(dst, std::bit_cast<std::uint32_t>(p));
    put_le(dst, r.ply);
    *dst++ = r.action;
    *dst++ = r.stm;
    *dst++ = static_cast<std::uint8_t>(r.outcome);
    *dst++ = r.temperature;
    *dst++ = r.pass;
    *dst++ = r.value_format;
    out.write(reinterpret_cast<const char *>(raw.data()), static_cast<std::streamsize>(raw.size()));
    if (!out)
      throw std::runtime_error("replay write failed");
  }

  bool read_replay_record(std::istream &in, ReplayRecord &r) {
    if (in.peek() == std::char_traits<char>::eof()) {
      if (in.bad())
        throw std::runtime_error("replay read failed");
      return false;
    }
    std::array<std::uint8_t, kReplayRecordBytes> raw;
    in.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(raw.size()));
    if (in.gcount() != static_cast<std::streamsize>(raw.size())) {
      if (in.bad())
        throw std::runtime_error("replay read failed");
      throw std::runtime_error("truncated replay record");
    }
    decode_replay_record(raw.data(), r);
    return true;
  }

  ReplayResumeInfo inspect_replay_file(const std::string &path) {
    ReplayResumeInfo info;
    std::error_code  ec;
    if (!std::filesystem::exists(path, ec)) {
      if (ec)
        throw std::runtime_error("cannot stat replay file '" + path + "': " + ec.message());
      return info;
    }
    if (!std::filesystem::is_regular_file(path, ec) || ec)
      throw std::runtime_error("replay path '" + path + "' is not a regular file");
    const std::uint64_t file_size = std::filesystem::file_size(path, ec);
    if (ec)
      throw std::runtime_error("cannot inspect size of '" + path + "': " + ec.message());
    if (file_size == 0)
      return info;
    if (file_size < kReplayRecordBytes)
      throw std::runtime_error("replay file '" + path + "' is smaller than one record");

    std::ifstream file(path, std::ios::binary);
    if (!file)
      throw std::runtime_error("cannot open replay file '" + path + "'");

    std::vector<std::uint8_t> chunk(256 * kReplayRecordBytes);
    std::vector<ReplayRecord> cur_game;
    cur_game.reserve(kMctsMaxPly);
    std::uint64_t offset = 0;

    while (offset < file_size) {
      const std::uint64_t remaining = file_size - offset;
      if (remaining < kReplayRecordBytes)
        break;
      const std::uint64_t full_records = std::min<std::uint64_t>(256, remaining / kReplayRecordBytes);
      const std::size_t   to_read      = static_cast<std::size_t>(full_records * kReplayRecordBytes);
      file.read(reinterpret_cast<char *>(chunk.data()), static_cast<std::streamsize>(to_read));
      if (file.gcount() != static_cast<std::streamsize>(to_read) || !file)
        throw std::runtime_error("failed reading replay file '" + path + "'");
      offset += to_read;

      for (std::uint64_t idx = 0; idx < full_records; ++idx) {
        ReplayRecord rec;
        decode_replay_record(chunk.data() + idx * kReplayRecordBytes, rec);
        if (!cur_game.empty() && rec.game_id != cur_game[0].game_id) {
          if (!validate_replay_game_prefix(cur_game))
            throw std::runtime_error("incomplete game before next game_id in '" + path + "'");
          ++info.complete_games;
          info.complete_samples += cur_game.size();
          info.valid_bytes += cur_game.size() * kReplayRecordBytes;
          cur_game.clear();
        }
        if (cur_game.empty() && rec.game_id != info.complete_games)
          throw std::runtime_error("noncontiguous game_id in '" + path + "' (expected " +
                                   std::to_string(info.complete_games) + ", got " + std::to_string(rec.game_id) + ")");
        if (cur_game.size() >= kMctsMaxPly)
          throw std::runtime_error("oversized replay game in '" + path + "'");
        cur_game.push_back(rec);
      }
    }

    if (!cur_game.empty() && validate_replay_game_prefix(cur_game)) {
      ++info.complete_games;
      info.complete_samples += cur_game.size();
      info.valid_bytes += cur_game.size() * kReplayRecordBytes;
    }
    info.truncated_bytes = file_size - info.valid_bytes;
    return info;
  }

  bool selfplay_selftest() {
    try {
      class Fake final : public Evaluator {
      public:
        int  calls = 0;
        void evaluate(std::span<const Board> boards, std::span<Evaluation> out, std::stop_token) override {
          ++calls;
          for (std::size_t i = 0; i < boards.size(); ++i)
            out[i] = {};
        }
      } fake;
      CachedEvaluator cache(fake, 1024);
      const Board     board = Board::start();
      Evaluation      output;
      cache.evaluate(std::span(&board, 1), std::span(&output, 1), {});
      cache.evaluate(std::span(&board, 1), std::span(&output, 1), {});
      const Board board_sym = board.symmetry(1);
      cache.evaluate(std::span(&board_sym, 1), std::span(&output, 1), {});
      if (fake.calls != 1 || cache.hits != 2 || cache.misses != 1 || cache.bytes() > 1024 ||
          !cache.probe_cached(board, output) || cache.probe_cached(Board{3, 4}, output) || cache.hits != 3)
        return false;
      CachedEvaluator            collision(fake, 300);
      const std::array<Board, 3> sequence{Board{1, 2}, Board{2, 1}, Board{1, 2}};
      for (const auto &b: sequence)
        collision.evaluate(std::span(&b, 1), std::span(&output, 1), {});
      if (collision.hits || collision.misses != 3)
        return false;
      CachedEvaluator assoc2(fake, 2 * sizeof(CompactEvalEntry));
      for (const auto &b: sequence)
        assoc2.evaluate(std::span(&b, 1), std::span(&output, 1), {});
      if (assoc2.hits != 1 || assoc2.misses != 2)
        return false;
      std::stop_source cancelled;
      cancelled.request_stop();
      output.value = 7;
      cache.evaluate(std::span(&board, 1), std::span(&output, 1), cancelled.get_token());
      if (output.value != 7)
        return false;
      SelfplayConfig pcr_config;
      pcr_config.simulations      = 8;
      pcr_config.fast_simulations = 2;
      pcr_config.full_search_prob = 0.25;
      pcr_config.tree_bytes       = 65536;
      const auto pcr_game         = selfplay_game(7, fake, pcr_config);
      if (pcr_game.empty())
        return false;
      validate_replay_game(pcr_game, pcr_config);
      bool has_fast = false, has_full = false;
      for (const auto &rec: pcr_game) {
        has_fast = has_fast || (rec.value_format == 2);
        has_full = has_full || (rec.value_format == 1);
      }
      if (!has_fast || !has_full)
        return false;

      const Board    xot_board = Board::start().play(19).play(34);
      SelfplayConfig adj_config;
      adj_config.simulations        = 4;
      adj_config.tree_bytes         = 65536;
      adj_config.adjudicate_empties = 10;
      const auto xot_game           = selfplay_game(9, fake, adj_config, xot_board, 0, 2);
      if (xot_game.empty() || xot_game[0].board != xot_board || xot_game[0].ply != 2)
        return false;
      validate_replay_game(xot_game, adj_config);

      SelfplayConfig config;
      config.simulations = 8;
      config.tree_bytes  = 65536;
      for (std::uint64_t id = 0; id < 4; ++id) {
        const auto a      = selfplay_game(id, fake, config);
        const auto b      = selfplay_game(id, cache, config);
        auto       legacy = a;
        for (auto &record: legacy) {
          record.outcome      = (record.outcome > 0) - (record.outcome < 0);
          record.value_format = 0;
        }
        validate_replay_game(legacy, config);
        std::ostringstream x, y;
        for (const auto &r: a)
          write_replay_record(x, r);
        for (const auto &r: b)
          write_replay_record(y, r);
        if (x.str() != y.str() || x.str().size() != a.size() * kReplayRecordBytes)
          return false;
        std::ostringstream old_bytes;
        for (const auto &r: legacy)
          write_replay_record(old_bytes, r);
        std::istringstream        old_input(old_bytes.str());
        std::vector<ReplayRecord> old_roundtrip;
        ReplayRecord              old_record;
        while (read_replay_record(old_input, old_record))
          old_roundtrip.push_back(old_record);
        if (old_roundtrip.size() != legacy.size())
          return false;
        validate_replay_game(old_roundtrip, config);
        for (int action: {19, 26, 37, 44})
          if (a[0].priors[action] != 0.25f)
            return false;
        std::istringstream truncated(x.str().substr(0, kReplayRecordBytes - 1));
        ReplayRecord       partial;
        bool               partial_rejected = false;
        try {
          read_replay_record(truncated, partial);
        } catch (const std::runtime_error &) {
          partial_rejected = true;
        }
        if (!partial_rejected)
          return false;
        std::istringstream        input(x.str());
        std::vector<ReplayRecord> read;
        ReplayRecord              r;
        while (read_replay_record(input, r))
          read.push_back(r);
        validate_replay_game(read, config);
        read[0].outcome = 9;
        bool rejected   = false;
        try {
          validate_replay_game(read, config);
        } catch (const std::runtime_error &) {
          rejected = true;
        }
        if (!rejected)
          return false;
      }
      ReplayRecord compatibility{};
      compatibility.outcome = 1;
      if (replay_value_target(compatibility) != 1.0f)
        return false;
      compatibility.outcome      = 127;
      compatibility.value_format = 1;
      if (replay_wdl_target(compatibility) != 1.0f || replay_margin_target(compatibility) != 1.0f)
        return false;
      compatibility.outcome = -64;
      if (replay_wdl_target(compatibility) >= 0 || replay_margin_target(compatibility) >= 0)
        return false;
      if (selfplay_seed(42, 0) == selfplay_seed(42, 1))
        return false;

      {
        const auto tmp_path = std::filesystem::temp_directory_path() / "islay_resume_selftest.bin";
        struct TempCleanup {
          std::filesystem::path p;
          ~TempCleanup() {
            std::error_code ec;
            std::filesystem::remove(p, ec);
          }
        } cleanup{tmp_path};
        std::error_code ec;
        std::filesystem::remove(tmp_path, ec);

        const auto empty_info = inspect_replay_file(tmp_path.string());
        if (empty_info.complete_games || empty_info.complete_samples || empty_info.valid_bytes ||
            empty_info.truncated_bytes)
          return false;

        std::uint64_t expected_samples = 0;
        {
          std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
          for (std::uint64_t id = 0; id < 3; ++id) {
            const auto g = selfplay_game(id, fake, config);
            expected_samples += g.size();
            for (const auto &rec: g)
              write_replay_record(out, rec);
          }
        }
        const std::uint64_t clean_bytes = expected_samples * kReplayRecordBytes;
        const auto          clean_info  = inspect_replay_file(tmp_path.string());
        if (clean_info.complete_games != 3 || clean_info.complete_samples != expected_samples ||
            clean_info.valid_bytes != clean_bytes || clean_info.truncated_bytes != 0)
          return false;

        const auto partial_game = selfplay_game(3, fake, config);
        if (partial_game.size() < 4)
          return false;
        const std::uint64_t extra_bytes = 3 * kReplayRecordBytes + 117;
        {
          std::ofstream out(tmp_path, std::ios::binary | std::ios::app);
          for (std::size_t i = 0; i < 3; ++i)
            write_replay_record(out, partial_game[i]);
          std::array<char, 117> junk{};
          out.write(junk.data(), static_cast<std::streamsize>(junk.size()));
        }
        const auto partial_info = inspect_replay_file(tmp_path.string());
        if (partial_info.complete_games != 3 || partial_info.complete_samples != expected_samples ||
            partial_info.valid_bytes != clean_bytes || partial_info.truncated_bytes != extra_bytes)
          return false;

        std::filesystem::resize_file(tmp_path, clean_bytes, ec);
        if (ec)
          return false;
        {
          std::ofstream out(tmp_path, std::ios::binary | std::ios::app);
          const auto    skipped = selfplay_game(5, fake, config);
          for (const auto &rec: skipped)
            write_replay_record(out, rec);
        }
        bool gap_rejected = false;
        try {
          (void) inspect_replay_file(tmp_path.string());
        } catch (const std::runtime_error &) {
          gap_rejected = true;
        }
        if (!gap_rejected)
          return false;

        std::filesystem::resize_file(tmp_path, clean_bytes, ec);
        if (ec)
          return false;
        auto adj_tail = selfplay_game(3, fake, adj_config, xot_board, 0, 2);
        if (adj_tail.size() < 3)
          return false;
        adj_tail[0].outcome = adj_tail[0].outcome == 0 ? 1 : static_cast<std::int8_t>(-adj_tail[0].outcome);
        {
          std::ofstream out(tmp_path, std::ios::binary | std::ios::app);
          for (std::size_t i = 0; i + 1 < adj_tail.size(); ++i)
            write_replay_record(out, adj_tail[i]);
          std::array<char, 17> junk{};
          out.write(junk.data(), static_cast<std::streamsize>(junk.size()));
        }
        const auto adj_partial_info = inspect_replay_file(tmp_path.string());
        if (adj_partial_info.complete_games != 3 || adj_partial_info.valid_bytes != clean_bytes ||
            adj_partial_info.truncated_bytes != (adj_tail.size() - 1) * kReplayRecordBytes + 17)
          return false;
      }

      return true;
    } catch (...) {
      return false;
    }
  }
} // namespace islay
