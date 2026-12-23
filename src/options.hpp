#ifndef ISLAY_OPTIONS_HPP
#define ISLAY_OPTIONS_HPP

#include <functional>
#include <ostream>
#include <string>
#include <vector>

namespace islay {

  enum class Rule { Othello, Reversi };

  [[nodiscard]] const char *rule_name(Rule r) noexcept;

  struct Options {
    Rule        rule              = Rule::Othello;
    int         perft_hash_mib    = 512;
    int         mcts_hash_mib     = 64;
    int         mcts_batch        = 12;
    bool        mcts_q_aware_stop = true;
    bool        mcts_root_halving = false;
    bool        mcts_adaptive_time = false;
    bool        mcts_async_batch   = false;
    std::string eval_file;
  };

  struct OptionSpec {
    std::string                                         name;
    std::string                                         type;
    std::string                                         def;
    std::vector<std::string>                            vars;
    long                                                min = 0;
    long                                                max = 0;
    std::function<bool(Options &, const std::string &)> apply;
  };

  [[nodiscard]] const std::vector<OptionSpec> &option_specs();

  bool apply_option(Options &opt, const std::string &name, const std::string &value);

  void print_option_specs(std::ostream &os);

} // namespace islay

#endif
