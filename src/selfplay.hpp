#ifndef ISLAY_SELFPLAY_HPP
#define ISLAY_SELFPLAY_HPP

#include <atomic>
#include <iosfwd>
#include <mutex>
#include <string>
#include <vector>

#include "mcts.hpp"

namespace islay {
  inline constexpr std::size_t kReplayRecordBytes = 560;

  struct SelfplayConfig {
    std::uint64_t seed               = 20260909;
    std::uint32_t simulations        = 128;
    std::uint32_t batch_size         = 1;
    std::size_t   tree_bytes         = 8 * 1024 * 1024;
    double        epsilon            = 0.25;
    double        alpha              = 0.3;
    std::uint16_t temperature_plies  = 16;
    std::uint16_t opening_plies      = 8;
    std::uint32_t fast_simulations   = 0;
    double        full_search_prob   = 1.0;
    std::uint8_t  adjudicate_empties = 0;
    bool          prune_policy       = true;
  };

  struct ReplayRecord {
    std::uint64_t                          game_id{};
    Board                                  board;
    Bitboard                               legal{};
    std::array<std::uint32_t, kPolicySize> visits{};
    std::array<float, kPolicySize>         priors{};
    std::uint16_t                          ply{};
    std::uint8_t                           action{}, stm{}, temperature{}, pass{};
    std::int8_t                            outcome{};
    std::uint8_t                           value_format{};
  };

  struct CompactEvalEntry {
    Board                                 board;
    std::array<std::int16_t, kPolicySize> logits{};
    bool                                  valid       = false;
    float                                 logit_scale = 0.0f;
    float                                 value       = 0.0f;
    float                                 margin      = 0.0f;
  };

  class CachedEvaluator final : public Evaluator {
  public:
    CachedEvaluator(Evaluator &backend, std::size_t bytes);
    void                      evaluate(std::span<const Board>, std::span<Evaluation>, std::stop_token) override;
    bool                      probe_cached(const Board &, Evaluation &) override;
    std::uint64_t             hits{}, misses{};
    [[nodiscard]] std::size_t bytes() const noexcept;

  private:
    Evaluator                    &backend_;
    std::vector<CompactEvalEntry> entries_;
    std::size_t                   pairs_{};
    bool                          lookup_canon(const Board &canon, int sym, Evaluation &out) const noexcept;
    void                          store_canon(const Board &canon, const Evaluation &out) noexcept;
  };

  class SharedEvalCache {
  public:
    explicit SharedEvalCache(std::size_t bytes);
    [[nodiscard]] std::size_t  bytes() const noexcept;
    bool                       lookup(const Board &canon, Evaluation &out) const;
    bool                       lookup_rotated(const Board &canon, int sym, Evaluation &out) const;
    void                       insert(const Board &canon, const Evaluation &out);
    std::atomic<std::uint64_t> hits{0}, misses{0};

  private:
    static constexpr std::size_t            kShards = 64;
    std::vector<CompactEvalEntry>           entries_;
    std::size_t                             pairs_{};
    mutable std::array<std::mutex, kShards> mutexes_;
  };

  class SharedCachedEvaluator final : public Evaluator {
  public:
    SharedCachedEvaluator(Evaluator &backend, SharedEvalCache &cache) : backend_(backend), cache_(cache) {}
    void evaluate(std::span<const Board>, std::span<Evaluation>, std::stop_token) override;
    bool probe_cached(const Board &, Evaluation &) override;

  private:
    Evaluator       &backend_;
    SharedEvalCache &cache_;
  };

  struct ReplayResumeInfo {
    std::uint64_t complete_games   = 0;
    std::uint64_t complete_samples = 0;
    std::uint64_t valid_bytes      = 0;
    std::uint64_t truncated_bytes  = 0;
  };

  [[nodiscard]] std::uint64_t             selfplay_seed(std::uint64_t master, std::uint64_t game_id) noexcept;
  [[nodiscard]] std::vector<ReplayRecord> selfplay_game(std::uint64_t id, Evaluator &, const SelfplayConfig &);
  [[nodiscard]] std::vector<ReplayRecord> selfplay_game(std::uint64_t id, Evaluator &, const SelfplayConfig &,
                                                        Board initial_board, std::uint8_t initial_stm,
                                                        std::uint16_t initial_ply);
  [[nodiscard]] bool                      validate_replay_game_prefix(std::span<const ReplayRecord>);
  void                                    validate_replay_game(std::span<const ReplayRecord>, const SelfplayConfig &);
  [[nodiscard]] ReplayResumeInfo          inspect_replay_file(const std::string &path);
  [[nodiscard]] float                     replay_wdl_target(const ReplayRecord &) noexcept;
  [[nodiscard]] float                     replay_margin_target(const ReplayRecord &) noexcept;
  [[nodiscard]] inline float replay_value_target(const ReplayRecord &r) noexcept { return replay_wdl_target(r); }
  void                       write_replay_record(std::ostream &, const ReplayRecord &);
  bool                       read_replay_record(std::istream &, ReplayRecord &);
  [[nodiscard]] bool         selfplay_selftest();
} // namespace islay
#endif
