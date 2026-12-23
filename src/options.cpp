#include "options.hpp"

#include <cctype>

namespace islay {
  namespace {

    [[nodiscard]] std::string to_lower(std::string s) {
      for (char &c: s)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      return s;
    }

    [[nodiscard]] bool iequals(const std::string &a, const std::string &b) { return to_lower(a) == to_lower(b); }

  } // namespace

  const char *rule_name(Rule r) noexcept { return r == Rule::Reversi ? "Reversi" : "Othello"; }

  const std::vector<OptionSpec> &option_specs() {
    static const std::vector<OptionSpec> specs = {
            OptionSpec{"Rule",
                       "combo",
                       "Othello",
                       {"Othello", "Reversi"},
                       0,
                       0,
                       [](Options &o, const std::string &v) {
                         if (iequals(v, "Othello")) {
                           o.rule = Rule::Othello;
                           return true;
                         }
                         if (iequals(v, "Reversi")) {
                           o.rule = Rule::Reversi;
                           return true;
                         }
                         return false;
                       }},
            OptionSpec{"EvalFile",
                       "string",
                       "<empty>",
                       {},
                       0,
                       0,
                       [](Options &o, const std::string &v) {
                         o.eval_file = v == "<empty>" ? "" : v;
                         return true;
                       }},
            OptionSpec{"MctsHash",
                       "spin",
                       "64",
                       {},
                       1,
                       4096,
                       [](Options &o, const std::string &v) {
                         try {
                           std::size_t parsed = 0;
                           const long  h      = std::stol(v, &parsed);
                           if (parsed != v.size() || h < 1 || h > 4096)
                             return false;
                           o.mcts_hash_mib = static_cast<int>(h);
                           return true;
                         } catch (...) {
                           return false;
                         }
                       }},
            OptionSpec{"MctsBatch",
                       "spin",
                       "12",
                       {},
                       1,
                       64,
                       [](Options &o, const std::string &v) {
                         try {
                           std::size_t parsed = 0;
                           const long  batch  = std::stol(v, &parsed);
                           if (parsed != v.size() || batch < 1 || batch > 64)
                             return false;
                           o.mcts_batch = static_cast<int>(batch);
                           return true;
                         } catch (...) {
                           return false;
                         }
                       }},
            OptionSpec{"MctsQAwareStop",
                       "check",
                       "true",
                       {},
                       0,
                       0,
                       [](Options &o, const std::string &v) {
                         if (iequals(v, "true")) {
                           o.mcts_q_aware_stop = true;
                           return true;
                         }
                         if (iequals(v, "false")) {
                           o.mcts_q_aware_stop = false;
                           return true;
                         }
                         return false;
                       }},
            OptionSpec{"MctsRootHalving",
                       "check",
                       "false",
                       {},
                       0,
                       0,
                       [](Options &o, const std::string &v) {
                         if (!iequals(v, "true") && !iequals(v, "false"))
                           return false;
                         o.mcts_root_halving = iequals(v, "true");
                         return true;
                       }},
            OptionSpec{"MctsAdaptiveTime",
                       "check",
                       "false",
                       {},
                       0,
                       0,
                       [](Options &o, const std::string &v) {
                         if (!iequals(v, "true") && !iequals(v, "false"))
                           return false;
                         o.mcts_adaptive_time = iequals(v, "true");
                         return true;
                       }},
            OptionSpec{"MctsAsyncBatch",
                       "check",
                       "false",
                       {},
                       0,
                       0,
                       [](Options &o, const std::string &v) {
                         if (!iequals(v, "true") && !iequals(v, "false"))
                           return false;
                         o.mcts_async_batch = iequals(v, "true");
                         return true;
                       }},
            OptionSpec{"PerftHash",
                       "spin",
                       "512",
                       {},
                       1,
                       65536,
                       [](Options &o, const std::string &v) {
                         try {
                           std::size_t parsed = 0;
                           const long  h      = std::stol(v, &parsed);
                           if (parsed != v.size() || h < 1 || h > 65536)
                             return false;
                           o.perft_hash_mib = static_cast<int>(h);
                           return true;
                         } catch (...) {
                           return false;
                         }
                       }},
    };
    return specs;
  }

  bool apply_option(Options &opt, const std::string &name, const std::string &value) {
    for (const OptionSpec &s: option_specs()) {
      if (iequals(s.name, name))
        return s.apply(opt, value);
    }
    return false;
  }

  void print_option_specs(std::ostream &os) {
    for (const OptionSpec &s: option_specs()) {
      os << "option name " << s.name << " type " << s.type << " default " << s.def;
      if (s.type == "combo") {
        for (const std::string &v: s.vars)
          os << " var " << v;
      } else if (s.type == "spin") {
        os << " min " << s.min << " max " << s.max;
      }
      os << '\n';
    }
  }

} // namespace islay
