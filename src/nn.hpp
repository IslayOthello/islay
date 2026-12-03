#ifndef ISLAY_NN_HPP
#define ISLAY_NN_HPP

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "board.hpp"
#include "evaluator.hpp"
#include "game.hpp"

namespace islay {

  inline constexpr int kNumResBlocks     = 8;
  inline constexpr int kChannels         = 64;
  inline constexpr int kBoardSpatial     = 64;
  inline constexpr int kKernelSpatial    = 9;
  inline constexpr int kNumParams        = 606025;
  inline constexpr int kNumBnStatsFloats = 2182;

  struct ModelWeights {
    std::vector<float> conv_stem_w;
    std::vector<float> bn_stem_gamma;
    std::vector<float> bn_stem_beta;
    std::vector<float> bn_stem_mean;
    std::vector<float> bn_stem_var;

    struct ResBlockWeights {
      std::vector<float> conv1_w;
      std::vector<float> bn1_gamma;
      std::vector<float> bn1_beta;
      std::vector<float> bn1_mean;
      std::vector<float> bn1_var;

      std::vector<float> conv2_w;
      std::vector<float> bn2_gamma;
      std::vector<float> bn2_beta;
      std::vector<float> bn2_mean;
      std::vector<float> bn2_var;
    };
    std::array<ResBlockWeights, kNumResBlocks> blocks;

    std::vector<float> conv_pol_w;
    std::vector<float> bn_pol_gamma;
    std::vector<float> bn_pol_beta;
    std::vector<float> bn_pol_mean;
    std::vector<float> bn_pol_var;
    std::vector<float> fc_pol_w;
    std::vector<float> fc_pol_b;

    std::vector<float> conv_val_w;
    std::vector<float> bn_val_gamma;
    std::vector<float> bn_val_beta;
    std::vector<float> bn_val_mean;
    std::vector<float> bn_val_var;
    std::vector<float> fc_val1_w;
    std::vector<float> fc_val1_b;
    std::vector<float> fc_val2_w;
    std::vector<float> fc_val2_b;

    ModelWeights();
    void                      init_random(std::uint64_t seed = 20260909);
    [[nodiscard]] std::size_t total_trainable_params() const noexcept;
    void                      apply_ema(const ModelWeights &current, float decay) noexcept;
  };

  struct FusedWeights {
    std::vector<float> stem_w;
    std::vector<float> stem_w_packed;
    std::vector<float> stem_b;

    struct FusedBlock {
      std::vector<float> conv1_w;
      std::vector<float> conv1_w_packed;
      std::vector<float> conv1_b;
      std::vector<float> conv2_w;
      std::vector<float> conv2_w_packed;
      std::vector<float> conv2_b;
    };
    std::array<FusedBlock, kNumResBlocks> blocks;

    std::vector<float> pol_conv_w;
    std::vector<float> pol_conv_b;
    std::vector<float> pol_fc_w;
    std::vector<float> pol_fc_b;

    std::vector<float> val_conv_w;
    std::vector<float> val_conv_b;
    std::vector<float> val_fc1_w;
    std::vector<float> val_fc1_b;
    std::vector<float> val_fc2_w;
    std::vector<float> val_fc2_b;

    FusedWeights();
    void fuse_from(const ModelWeights &src);
  };

  struct TrainingSample {
    Board                          board;
    Bitboard                       legal_moves{0};
    bool                           forced_pass{false};
    std::array<float, kPolicySize> target_policy{};
    float                          target_wdl{0.0f};
    float                          target_margin{0.0f};
  };

  struct OptimizerConfig {
    float learning_rate = 0.01f;
    float momentum      = 0.9f;
    float weight_decay  = 0.0001f;
    float grad_clip     = 5.0f;
  };

  class NativeNeuralNet {
  public:
    NativeNeuralNet();
    explicit NativeNeuralNet(const std::string &checkpoint_path);
    ~NativeNeuralNet();

    void evaluate_board(const Board &board, Evaluation &output, bool mask_legal = true) const;
    void evaluate_batch(std::span<const Board> boards, std::span<Evaluation> outputs, bool mask_legal = true) const;

    struct TrainMetrics {
      float total_loss{0.0f};
      float policy_loss{0.0f};
      float value_loss{0.0f};
      float grad_norm{0.0f};
    };
    TrainMetrics train_batch(std::span<const TrainingSample> batch, const OptimizerConfig &opt_cfg);

    void save(const std::string &path, std::uint64_t training_steps = 0, bool use_ema = false) const;
    void load(const std::string &path);
    void update_fused_weights();

    void update_ema(float decay = 0.999f) noexcept;
    void fuse_ema() noexcept;

    [[nodiscard]] std::uint64_t training_steps() const noexcept { return training_steps_; }
    void                        set_training_steps(std::uint64_t s) noexcept { training_steps_ = s; }

    [[nodiscard]] const ModelWeights &weights() const noexcept { return weights_; }
    [[nodiscard]] ModelWeights       &weights() noexcept { return weights_; }
    [[nodiscard]] const ModelWeights &ema_weights() const noexcept { return ema_weights_; }

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    ModelWeights          weights_;
    ModelWeights          ema_weights_;
    bool                  ema_initialized_{false};
    FusedWeights          fused_;
    std::uint64_t         training_steps_{0};
  };

  class NativeNeuralEvaluator final : public Evaluator {
  public:
    explicit NativeNeuralEvaluator(std::shared_ptr<NativeNeuralNet> net, bool mask_legal = true);
    void evaluate(std::span<const Board> boards, std::span<Evaluation> outputs, std::stop_token stop) override;
    [[nodiscard]] std::string description() const override;

  private:
    std::shared_ptr<NativeNeuralNet> net_;
    bool                             mask_legal_{true};
  };

  [[nodiscard]] bool nn_selftest();

} // namespace islay

#endif
