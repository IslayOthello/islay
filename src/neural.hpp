#ifndef ISLAY_NEURAL_HPP
#define ISLAY_NEURAL_HPP

#include <memory>
#include <string>

#include "evaluator.hpp"

namespace islay {
  inline constexpr int      kNeuralInputSize   = 128;
  inline constexpr int      kNeuralInputSizeV3 = 384;
  inline constexpr int      kNeuralMaxBatch    = 128;
  void                      encode_neural_board(const Board &board, std::span<float, kNeuralInputSize> planes);
  void                      encode_neural_board_v3(const Board &board, std::span<float, kNeuralInputSizeV3> planes);
  [[nodiscard]] bool        neural_selftest();
  [[nodiscard]] const char *neural_backend() noexcept;
  [[nodiscard]] const char *neural_runtime_version() noexcept;

  class NeuralEvaluator final : public Evaluator {
  public:
    explicit NeuralEvaluator(const std::string &path, bool optimize = true, bool allow_coreml = true,
                             int static_coreml_batch = 0);
    ~NeuralEvaluator() override;
    void evaluate(std::span<const Board> boards, std::span<Evaluation> outputs, std::stop_token stop) override;
    [[nodiscard]] std::string description() const override { return description_; }

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string           description_;
  };
} // namespace islay

#endif
