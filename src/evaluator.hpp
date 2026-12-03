#ifndef ISLAY_EVALUATOR_HPP
#define ISLAY_EVALUATOR_HPP

#include <array>
#include <span>
#include <stop_token>

#include "game.hpp"

namespace islay {

  struct Evaluation {
    std::array<float, kPolicySize> logits{};
    float                          value{};
    float                          margin{};
  };

  class Evaluator {
  public:
    virtual ~Evaluator()                                                                                      = default;
    virtual void evaluate(std::span<const Board> boards, std::span<Evaluation> outputs, std::stop_token stop) = 0;
    virtual bool probe_cached(const Board &, Evaluation &) { return false; }
    [[nodiscard]] virtual std::string description() const { return "evaluator"; }
  };

} // namespace islay

#endif
