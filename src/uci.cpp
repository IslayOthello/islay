#include "uci.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "board.hpp"
#include "endgame.hpp"
#include "game.hpp"
#include "hash.hpp"
#include "mcts.hpp"
#include "movegen.hpp"
#include "neural.hpp"
#include "nn.hpp"
#include "options.hpp"
#include "perft.hpp"
#include "search_controller.hpp"
#include "selfplay.hpp"
#include "train.hpp"

namespace islay {
  namespace {

    constexpr const char *kName   = "islay 0.1.0";
    constexpr const char *kAuthor = "islay";

    using Clock = std::chrono::steady_clock;

    [[nodiscard]] double us_since(Clock::time_point t0) {
      return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
    }

    [[nodiscard]] std::string time_string(double elapsed_us) {
      std::ostringstream os;
      os.setf(std::ios::fixed);
      os.precision(9);
      os << elapsed_us / 1'000'000.0;
      return os.str();
    }

    [[nodiscard]] std::string grouped_count(std::string digits) {
      for (std::size_t pos = digits.size(); pos > 3;) {
        pos -= 3;
        digits.insert(pos, 1, ',');
      }
      return digits;
    }

    [[nodiscard]] std::string nps_string(std::uint64_t nodes, double elapsed_us) {
      if (elapsed_us <= 0.0)
        return "inf";
      std::ostringstream os;
      os.setf(std::ios::fixed);
      os.precision(0);
      os << nodes / (elapsed_us / 1'000'000.0);
      return os.str();
    }

    [[nodiscard]] Color color_of(char stm) noexcept {
      return (stm == 'O' || stm == 'o' || stm == 'W' || stm == 'w') ? Color::White : Color::Black;
    }

    [[nodiscard]] std::string format_duration(double seconds) {
      if (seconds < 60.0) {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(1) << seconds << "s";
        return ss.str();
      }
      const int mins = static_cast<int>(seconds) / 60;
      const int secs = static_cast<int>(seconds) % 60;
      return std::to_string(mins) + "m " + std::to_string(secs) + "s";
    }

    volatile std::sig_atomic_t g_datagen_interrupted = 0;

    void handle_datagen_sigint(int) noexcept {
      g_datagen_interrupted = 1;
#ifdef _WIN32
      std::signal(SIGINT, SIG_DFL);
#endif
    }

    class ScopedDatagenSigint {
    public:
      ScopedDatagenSigint() noexcept {
        g_datagen_interrupted = 0;
#ifdef _WIN32
        prev_ = std::signal(SIGINT, handle_datagen_sigint);
#else
        struct sigaction sa{};
        sa.sa_handler = handle_datagen_sigint;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = SA_RESETHAND;
        if (sigaction(SIGINT, &sa, &prev_) == 0)
          installed_ = true;
#endif
      }
      ~ScopedDatagenSigint() {
#ifdef _WIN32
        std::signal(SIGINT, prev_);
#else
        if (installed_)
          sigaction(SIGINT, &prev_, nullptr);
#endif
      }
      ScopedDatagenSigint(const ScopedDatagenSigint &)            = delete;
      ScopedDatagenSigint &operator=(const ScopedDatagenSigint &) = delete;

    private:
#ifdef _WIN32
      void (*prev_)(int) = SIG_DFL;
#else
      struct sigaction prev_{};
      bool             installed_ = false;
#endif
    };

    class CentralBatcher {
    public:
      explicit CentralBatcher(Evaluator &backend, std::size_t max_batch = 128) :
          backend_(backend), max_batch_(max_batch) {
        server_ = std::thread(&CentralBatcher::run, this);
      }
      ~CentralBatcher() { stop(); }

      void stop() {
        {
          const std::lock_guard lock(mutex_);
          if (stopping_)
            return;
          stopping_ = true;
        }
        cv_server_.notify_all();
        if (server_.joinable())
          server_.join();
      }

      void evaluate(std::span<const Board> boards, std::span<Evaluation> outputs, std::stop_token stop) {
        if (boards.empty() || stop.stop_requested())
          return;
        Request req(boards, outputs, stop);
        {
          const std::lock_guard lock(mutex_);
          queue_.push_back(&req);
          queued_boards_ += boards.size();
        }
        cv_server_.notify_one();
        std::unique_lock lock(req.mutex);
        req.cv.wait(lock, [&] { return req.done; });
        if (req.error)
          std::rethrow_exception(req.error);
      }

    private:
      struct Request {
        Request(std::span<const Board> b, std::span<Evaluation> o, std::stop_token s) :
            boards(b), outputs(o), stop(s) {}
        std::span<const Board>  boards;
        std::span<Evaluation>   outputs;
        std::stop_token         stop;
        std::mutex              mutex;
        std::condition_variable cv;
        bool                    done = false;
        std::exception_ptr      error;
      };

      void run() {
        std::vector<Request *>  batch_reqs;
        std::vector<Board>      batch_boards;
        std::vector<Evaluation> batch_outputs;
        batch_boards.reserve(max_batch_);
        batch_outputs.reserve(max_batch_);

        while (true) {
          batch_reqs.clear();
          batch_boards.clear();
          std::unique_lock lock(mutex_);
          cv_server_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
          if (stopping_ && queue_.empty())
            break;
          if (queued_boards_ < 64 && !stopping_) {
            cv_server_.wait_for(lock, std::chrono::microseconds(300),
                                [&] { return stopping_ || queued_boards_ >= 64; });
          }
          while (!queue_.empty()) {
            Request *r = queue_.front();
            if (!batch_boards.empty() && batch_boards.size() + r->boards.size() > max_batch_)
              break;
            queue_.pop_front();
            queued_boards_ -= r->boards.size();
            batch_reqs.push_back(r);
            batch_boards.insert(batch_boards.end(), r->boards.begin(), r->boards.end());
            if (batch_boards.size() >= max_batch_)
              break;
          }
          lock.unlock();

          if (batch_boards.empty())
            continue;
          std::exception_ptr err;
          try {
            batch_outputs.resize(batch_boards.size());
            backend_.evaluate(batch_boards, batch_outputs, {});
          } catch (...) {
            err = std::current_exception();
          }
          std::size_t offset = 0;
          for (Request *r: batch_reqs) {
            if (!err) {
              std::copy_n(batch_outputs.begin() + static_cast<std::ptrdiff_t>(offset), r->boards.size(),
                          r->outputs.begin());
            }
            offset += r->boards.size();
            {
              const std::lock_guard rlock(r->mutex);
              r->error = err;
              r->done  = true;
              r->cv.notify_one();
            }
          }
        }
      }

      Evaluator              &backend_;
      std::size_t             max_batch_;
      std::mutex              mutex_;
      std::condition_variable cv_server_;
      std::deque<Request *>   queue_;
      std::size_t             queued_boards_ = 0;
      bool                    stopping_      = false;
      std::thread             server_;
    };

    class CentralBatchClient final : public Evaluator {
    public:
      explicit CentralBatchClient(CentralBatcher &batcher) : batcher_(batcher) {}
      void evaluate(std::span<const Board> boards, std::span<Evaluation> outputs, std::stop_token stop) override {
        batcher_.evaluate(boards, outputs, stop);
      }

    private:
      CentralBatcher &batcher_;
    };

    class Engine {
    public:
      void run() {
        std::ios::sync_with_stdio(false);
        std::cin.tie(nullptr);
        std::string line;
        while (std::getline(std::cin, line)) {
          std::istringstream is(line);
          std::string        cmd;
          if (!(is >> cmd))
            continue;
          if (cmd == "quit" || cmd == "exit") {
            break;
          }
          if (cmd == "position" || cmd == "ucinewgame" || cmd == "setoption" || cmd == "go" || cmd == "datagen" ||
              cmd == "train" || cmd == "value" || cmd == "eval" || cmd == "policy" ||
              (debug_ && (cmd == "test" || cmd == "selftest" || cmd == "bench")))
            search_.cancel();
          dispatch(cmd, is);
          flush_output();
        }
        search_.cancel();
      }

    private:
      Board                      board_ = Board::start();
      Color                      stm_   = Color::Black;
      Options                    options_{};
      int                        perft_tt_mib_ = 512;
      PerftTT                    tt_{512};
      bool                       debug_ = false;
      std::ostringstream         out_;
      std::mutex                 output_mutex_;
      SearchController           search_{std::cout, output_mutex_};
      std::shared_ptr<Evaluator> neural_;

      void flush_output() {
        const std::lock_guard lock(output_mutex_);
        std::cout << out_.str() << std::flush;
        out_.str("");
        out_.clear();
      }

      void dispatch(const std::string &cmd, std::istringstream &is) {
        if (cmd == "stop") {
          search_.stop();
          return;
        }
        if (cmd == "isready") {
          out_ << "readyok\n";
          return;
        }
        if (cmd == "debug") {
          cmd_debug(is);
          return;
        }

        if (cmd == "uci") {
          out_ << "id name " << kName << '\n' << "id author " << kAuthor << '\n';
          print_option_specs(out_);
          out_ << "uciok\n";
        } else if (cmd == "ucinewgame") {
          board_ = Board::start();
          stm_   = Color::Black;
          tt_.clear();
          search_.clear_tree();
        } else if (cmd == "position") {
          cmd_position(is);
        } else if (cmd == "setoption") {
          cmd_setoption(is);
        } else if (cmd == "go") {
          cmd_go(is);
        } else if (cmd == "datagen") {
          cmd_datagen(is);
        } else if (cmd == "train") {
          cmd_train(is);
        } else if (cmd == "value" || cmd == "eval") {
          cmd_value();
        } else if (cmd == "policy") {
          cmd_policy();
        } else if (is_debug_command(cmd)) {
          if (!debug_)
            unknown(cmd);
          else
            dispatch_debug(cmd, is);
        } else {
          unknown(cmd);
        }
      }

      void unknown(const std::string &cmd) { out_ << "info error: unknown command '" << cmd << "'\n"; }

      [[nodiscard]] static bool is_debug_command(const std::string &c) noexcept {
        return c == "d" || c == "display" || c == "board" || c == "bench" || c == "test" || c == "selftest" ||
               c == "backend";
      }

      void dispatch_debug(const std::string &cmd, std::istringstream &is) {
        if (cmd == "d" || cmd == "display" || cmd == "board") {
          board_.print(stm_, out_);
        } else if (cmd == "bench") {
          cmd_bench(is);
        } else if (cmd == "test" || cmd == "selftest") {
          cmd_test();
        } else if (cmd == "backend") {
          out_ << "movegen backend: " << movegen_backend() << '\n';
          out_ << "neural backend: " << neural_backend() << '\n';
        }
      }

      void cmd_debug(std::istringstream &is) {
        std::string tok;
        if (!(is >> tok)) {
          out_ << "info string debug " << (debug_ ? "on" : "off") << '\n';
          return;
        }
        if (tok == "on") {
          debug_ = true;
        } else if (tok == "off") {
          debug_ = false;
        } else {
          out_ << "info error: expected 'debug on' or 'debug off'\n";
          return;
        }
        out_ << "info string debug " << (debug_ ? "on" : "off") << '\n';
      }

      void cmd_setoption(std::istringstream &is) {
        std::string tok;
        if (!(is >> tok) || tok != "name") {
          out_ << "info error: expected 'setoption name <Name> value <Value>'\n";
          return;
        }
        std::vector<std::string> name_toks, value_toks;
        bool                     in_value = false;
        while (is >> tok) {
          if (!in_value && tok == "value") {
            in_value = true;
          } else {
            (in_value ? value_toks : name_toks).push_back(tok);
          }
        }
        const auto join = [](const std::vector<std::string> &v) {
          std::string s;
          for (std::size_t i = 0; i < v.size(); ++i) {
            if (i)
              s += ' ';
            s += v[i];
          }
          return s;
        };
        const std::string name      = join(name_toks);
        const std::string value     = join(value_toks);
        Options           candidate = options_;
        if (apply_option(candidate, name, value)) {
          std::string lower_name = name;
          for (auto &c: lower_name)
            c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
          if (lower_name == "evalfile") {
            try {
              std::shared_ptr<Evaluator> loaded;
              if (!candidate.eval_file.empty()) {
                bool          is_native = false;
                std::ifstream probe(candidate.eval_file, std::ios::binary);
                if (probe) {
                  char magic[8] = {};
                  probe.read(magic, 8);
                  if (std::memcmp(magic, "ISLAYNET", 8) == 0)
                    is_native = true;
                }
                if (is_native) {
                  auto net = std::make_shared<NativeNeuralNet>(candidate.eval_file);
                  loaded   = std::make_shared<NativeNeuralEvaluator>(net, true);
                } else {
                  loaded = std::make_shared<NeuralEvaluator>(candidate.eval_file);
                }
              }
              neural_ = std::move(loaded);
            } catch (const std::exception &failure) {
              std::string error = failure.what();
              std::replace(error.begin(), error.end(), '\n', ' ');
              std::replace(error.begin(), error.end(), '\r', ' ');
              out_ << "info error: EvalFile rejected; previous evaluator retained: " << error << '\n';
              return;
            }
          }
          options_ = std::move(candidate);
          if (perft_tt_mib_ != options_.perft_hash_mib) {
            perft_tt_mib_ = options_.perft_hash_mib;
            tt_.resize(static_cast<std::size_t>(perft_tt_mib_));
          } else {
            tt_.clear();
          }
          search_.clear_tree();
          clear_endgame_tt();
          out_ << "info string option " << name << " = " << value << '\n';
        } else {
          out_ << "info error: unknown option or invalid value: '" << name << "' = '" << value << "'\n";
        }
      }

      void cmd_position(std::istringstream &is) {
        std::string tok;
        if (!(is >> tok))
          return;

        Board tb;
        Color ts;
        if (tok == "startpos") {
          tb = Board::start();
          ts = Color::Black;
        } else if (tok == "fen") {
          std::string diagram, stmtok;
          if (!(is >> diagram >> stmtok)) {
            out_ << "info error: 'position fen' needs <diagram> <stm>\n";
            return;
          }
          if (!tb.set(diagram, stmtok.empty() ? '?' : stmtok[0])) {
            out_ << "info error: invalid diagram/side-to-move\n";
            return;
          }
          ts = color_of(stmtok[0]);
        } else {
          out_ << "info error: expected 'startpos' or 'fen'\n";
          return;
        }

        bool has_moves = false;
        if ((is >> tok) && tok == "moves") {
          std::string mv;
          while (is >> mv) {
            has_moves       = true;
            const Square sq = parse_square(mv);
            if (sq == PASS) {
              if (options_.rule != Rule::Othello || tb.has_moves() || !tb.passed().has_moves()) {
                out_ << "info error: illegal pass\n";
                return;
              }
              tb = tb.passed();
              ts = ~ts;
            } else if (sq != NOMOVE && (tb.moves() & square_bb(sq))) {
              tb = tb.play(sq);
              ts = ~ts;
            } else {
              out_ << "info error: illegal move '" << mv << "'\n";
              return;
            }
          }
        }
        if (!has_moves)
          search_.clear_tree();
        board_ = tb;
        stm_   = ts;
      }

      void cmd_go(std::istringstream &is) {
        std::string tok;
        if (!(is >> tok)) {
          out_ << "info error: expected go perft, nodes, movetime or infinite\n";
          return;
        }
        if (tok != "perft") {
          cmd_search(tok, is);
          return;
        }
        int depth = 0;
        if (!(is >> depth) || depth < 0) {
          out_ << "info error: 'go perft' needs a non-negative integer depth\n";
          return;
        }
        bool use_cache = true;
        if (is >> tok) {
          if (tok != "nocache") {
            out_ << "info error: expected 'go perft <depth> [nocache]'\n";
            return;
          }
          use_cache = false;
          if (is >> tok) {
            out_ << "info error: unexpected perft argument '" << tok << "'\n";
            return;
          }
        }
        run_perft(depth, use_cache);
      }

      void cmd_search(std::string tok, std::istringstream &is) {
        MctsLimits limits;
        limits.simulations            = std::numeric_limits<std::uint64_t>::max();
        limits.tree_bytes             = static_cast<std::size_t>(options_.mcts_hash_mib) * 1024 * 1024;
        limits.batch_size             = options_.mcts_batch;
        limits.q_aware_early_stop     = options_.mcts_q_aware_stop;
        limits.root_halving           = options_.mcts_root_halving;
        limits.async_batch            = options_.mcts_async_batch;
        limits.endgame_solver_empties = 16;
        limits.endgame_margin_empties = 12;
        limits.root_endgame_empties   = 18;

        bool          nodes = false, timed = false, infinite = false;
        std::uint64_t milliseconds = 0;

        std::int64_t wtime = -1, btime = -1, winc = 0, binc = 0, movestogo = 0;

        auto parse_i64 = [&](std::int64_t &out) -> bool {
          std::string v;
          if (!(is >> v))
            return false;
          auto res = std::from_chars(v.data(), v.data() + v.size(), out);
          return res.ec == std::errc{} && res.ptr == v.data() + v.size();
        };
        auto parse_u64 = [&](std::uint64_t &out) -> bool {
          std::string v;
          if (!(is >> v))
            return false;
          auto res = std::from_chars(v.data(), v.data() + v.size(), out);
          return res.ec == std::errc{} && res.ptr == v.data() + v.size();
        };

        std::string parse_error;

        do {
          if (tok == "infinite") {
            if (nodes || timed) {
              parse_error = "'infinite' cannot be combined with another limit";
              break;
            }
            if (infinite) {
              parse_error = "duplicate 'infinite'";
              break;
            }
            infinite = true;
          } else if (tok == "nodes") {
            if (infinite) {
              parse_error = "'infinite' cannot be combined with another limit";
              break;
            }
            if (nodes) {
              parse_error = "duplicate 'nodes'";
              break;
            }
            std::uint64_t n = 0;
            if (!parse_u64(n)) {
              parse_error = "invalid or missing value for 'nodes'";
              break;
            }
            limits.simulations = n;
            nodes              = true;
          } else if (tok == "movetime") {
            if (infinite) {
              parse_error = "'infinite' cannot be combined with another limit";
              break;
            }
            if (timed) {
              parse_error = "duplicate 'movetime'";
              break;
            }
            std::uint64_t n = 0;
            if (!parse_u64(n) || n > 86'400'000) {
              parse_error = "invalid search limit (movetime maximum 86400000 ms)";
              break;
            }
            milliseconds = n;
            timed        = true;
          } else if (tok == "wtime") {
            parse_i64(wtime);
          } else if (tok == "btime") {
            parse_i64(btime);
          } else if (tok == "winc") {
            parse_i64(winc);
          } else if (tok == "binc") {
            parse_i64(binc);
          } else if (tok == "movestogo") {
            parse_i64(movestogo);
          }
        } while (is >> tok);

        if (!parse_error.empty()) {
          out_ << "info error: " << parse_error << '\n';
          return;
        }

        const bool has_tc = (wtime >= 0 && btime >= 0);

        if (!infinite && !nodes && !timed && !has_tc) {
          out_ << "info error: expected go nodes <N> [movetime <MS>], "
                  "movetime <MS>, wtime <MS> btime <MS> [...], or infinite\n";
          return;
        }

        if (options_.rule != Rule::Othello) {
          out_ << "info error: MCTS supports Rule=Othello only\n";
          return;
        }
        out_ << "info string evaluator "
             << (neural_ ? neural_->description() : "uniform (P2 scaffold; no trained network)") << '\n';
        flush_output();

        if (timed) {
          const std::uint64_t margin = (milliseconds >= 10) ? 3 : (milliseconds > 2 ? 1 : 0);
          limits.deadline            = Clock::now() + std::chrono::milliseconds(milliseconds - margin);
        } else if (!nodes && has_tc) {
          const bool         we_are_black = (stm_ == Color::Black);
          const std::int64_t our_time     = we_are_black ? btime : wtime;
          const std::int64_t our_inc      = we_are_black ? binc : winc;
          if (our_time > 0) {

            const int disc_count = board_.count();
            const int ply_played = disc_count - 4;

            std::int64_t remaining;
            if (movestogo > 0) {
              remaining = movestogo;
            } else {
              const int total_ply = 46;
              const int ply_left  = std::max(1, total_ply - ply_played);
              remaining           = std::max(std::int64_t{1}, static_cast<std::int64_t>((ply_left + 1) / 2));
            }

            double importance;
            if (ply_played <= 10)
              importance = 1.00;
            else if (ply_played <= 25)
              importance = 1.00 + 0.40 * (ply_played - 10) / 15.0;
            else if (ply_played <= 40)
              importance = 1.40 - 0.40 * (ply_played - 25) / 15.0;
            else
              importance = 1.00 - 0.30 * std::min((ply_played - 40) / 20.0, 1.0);

            const std::int64_t reserve = std::max(std::int64_t{150}, our_time / 100);
            const std::int64_t usable  = std::max(std::int64_t{10}, our_time - reserve);

            const double base = static_cast<double>(usable) / static_cast<double>(remaining);
            const double inc  = static_cast<double>(our_inc) * 0.85;

            std::int64_t alloc = static_cast<std::int64_t>(base * importance + inc);

            alloc = std::min(alloc, usable * 3 / 10);
            alloc = std::max(alloc, std::int64_t{10});

            constexpr std::int64_t ipc_margin = 8;
            const auto             now        = Clock::now();
            limits.deadline                   = now + std::chrono::milliseconds(alloc - ipc_margin);
            if (options_.mcts_adaptive_time && !options_.mcts_root_halving && disc_count < 46) {
              const auto hard_alloc = std::max(alloc, std::min(alloc + alloc / 2, usable * 3 / 10));
              limits.soft_deadline  = limits.deadline;
              limits.deadline       = now + std::chrono::milliseconds(hard_alloc - ipc_margin);
            }
          }
        }

        try {
          if (infinite)
            limits.root_endgame_empties = 0;
          search_.start(board_, options_.rule, limits, infinite, neural_);
        } catch (const std::exception &error) {
          out_ << "info error: could not start search: " << error.what() << '\n';
        }
      }

      void run_perft(int depth, bool use_cache) {
        if (depth < 1) {
          out_ << "Nodes searched: 1\nTime: 0.000000000 s\n";
          return;
        }

        const Rule         rule  = options_.rule;
        const auto         t0    = Clock::now();
        std::uint64_t      total = 0;
        std::ostringstream lines;

        const auto count_child = [&](const Board &child) -> std::uint64_t {
          if (depth == 1)
            return 1;
          return use_cache ? perft_cached(child, depth - 1, tt_, rule) : perft(child, depth - 1, rule);
        };

        Bitboard moves = board_.moves();
        if (moves) {
          while (moves) {
            const Square        sq  = pop_lsb(moves);
            const std::uint64_t cnt = count_child(board_.play(sq));
            lines << square_to_string(sq) << ": " << cnt << '\n';
            total += cnt;
          }
        } else if (rule == Rule::Othello && board_.passed().has_moves()) {
          const std::uint64_t cnt = count_child(board_.passed());
          lines << "pass: " << cnt << '\n';
          total = cnt;
        } else {
          lines << "(game over)\n";
        }

        const double elapsed_us = us_since(t0);
        out_ << lines.str() << '\n'
             << "Nodes searched: " << grouped_count(std::to_string(total)) << '\n'
             << "Time: " << time_string(elapsed_us) << " s\n"
             << "Speed: " << grouped_count(nps_string(total, elapsed_us)) << " N/s\n";
      }

      void cmd_datagen(std::istringstream &is) {
        if (options_.rule != Rule::Othello) {
          out_ << "info error: datagen supports Rule=Othello only\n";
          return;
        }

        std::uint64_t games            = 10;
        std::uint32_t sims             = 64;
        std::uint32_t fast_sims        = 0;
        double        full_search_prob = 1.0;
        std::uint32_t threads          = std::max(1u, std::thread::hardware_concurrency());
        std::uint32_t batch_size       = 16;
        std::uint64_t seed             = 20260909;
        std::uint32_t cache_mib        = 64;
        std::string   output_file      = "data.bin";
        std::string   openings_file;
        double        opening_prob       = 0.75;
        std::uint32_t adjudicate_empties = 12;
        bool          prune_policy       = true;
        bool          allow_coreml       = true;
        bool          resume             = false;

        std::string tok;
        while (is >> tok) {
          if (tok == "games" || tok == "-g") {
            if (!(is >> games) || games == 0) {
              out_ << "info error: invalid games count\n";
              return;
            }
          } else if (tok == "sims" || tok == "-s") {
            if (!(is >> sims) || sims == 0) {
              out_ << "info error: invalid sims count\n";
              return;
            }
          } else if (tok == "fast" || tok == "fast-sims") {
            if (!(is >> fast_sims)) {
              out_ << "info error: invalid fast-sims count\n";
              return;
            }
          } else if (tok == "full-prob" || tok == "full-search-prob") {
            if (!(is >> full_search_prob) || full_search_prob <= 0.0 || full_search_prob > 1.0) {
              out_ << "info error: invalid full-prob (0 < p <= 1)\n";
              return;
            }
          } else if (tok == "threads" || tok == "-t") {
            if (!(is >> threads) || threads == 0) {
              out_ << "info error: invalid threads count\n";
              return;
            }
          } else if (tok == "batch" || tok == "batch-size") {
            if (!(is >> batch_size) || batch_size == 0 || batch_size > 64) {
              out_ << "info error: invalid inference batch size (1..64)\n";
              return;
            }
          } else if (tok == "output" || tok == "file" || tok == "-o") {
            if (!(is >> output_file) || output_file.empty()) {
              out_ << "info error: invalid output file\n";
              return;
            }
          } else if (tok == "openings" || tok == "opening-file") {
            if (!(is >> openings_file) || openings_file.empty()) {
              out_ << "info error: invalid openings file\n";
              return;
            }
          } else if (tok == "opening-prob" || tok == "xot-prob") {
            if (!(is >> opening_prob) || !std::isfinite(opening_prob) || opening_prob < 0.0 || opening_prob > 1.0) {
              out_ << "info error: invalid opening-prob (0 <= p <= 1)\n";
              return;
            }
          } else if (tok == "adjudicate" || tok == "adj") {
            if (!(is >> adjudicate_empties) || adjudicate_empties > 18) {
              out_ << "info error: invalid adjudicate empties (0..18)\n";
              return;
            }
          } else if (tok == "no-prune") {
            prune_policy = false;
          } else if (tok == "seed") {
            if (!(is >> seed)) {
              out_ << "info error: invalid seed\n";
              return;
            }
          } else if (tok == "cache" || tok == "cache-mib") {
            if (!(is >> cache_mib) || cache_mib == 0 || cache_mib > 4096) {
              out_ << "info error: invalid cache size (1..4096 MiB)\n";
              return;
            }
          } else if (tok == "coreml") {
            allow_coreml = true;
          } else if (tok == "no-coreml" || tok == "cpu") {
            allow_coreml = false;
          } else if (tok == "resume") {
            resume = true;
          } else {
            try {
              std::size_t pos = 0;
              const auto  val = std::stoull(tok, &pos);
              if (pos == tok.size() && val > 0) {
                games = val;
              } else {
                out_ << "info error: unexpected datagen argument '" << tok << "'\n";
                return;
              }
            } catch (...) {
              out_ << "info error: unexpected datagen argument '" << tok << "'\n";
              return;
            }
          }
        }

        if (fast_sims > sims) {
          out_ << "info error: fast-sims cannot exceed sims\n";
          return;
        }

        struct DatagenOpening {
          Board         board;
          std::uint8_t  stm{};
          std::uint16_t ply{};
        };
        std::vector<DatagenOpening> openings;
        if (!openings_file.empty()) {
          try {
            std::ifstream in(openings_file);
            if (!in)
              throw std::runtime_error("cannot open openings file '" + openings_file + "'");
            std::string line;
            while (std::getline(in, line)) {
              std::istringstream ls(line);
              std::string        op_tok;
              if (!(ls >> op_tok) || op_tok[0] == '#')
                continue;
              Board         ob  = Board::start();
              std::uint8_t  stm = 0;
              std::uint16_t ply = 0;
              if (op_tok == "fen") {
                std::string diag, stmtok;
                if (!(ls >> diag >> stmtok) || !ob.set(diag, stmtok[0]))
                  throw std::runtime_error("invalid fen opening in '" + openings_file + "'");
                stm = (color_of(stmtok[0]) == Color::White) ? 1 : 0;
                ply = static_cast<std::uint16_t>(std::max(0, ob.count() - 4));
              } else {
                auto apply_mv = [&](const std::string &mv) {
                  if (mv == "startpos" || mv == "moves")
                    return;
                  const Square sq = parse_square(mv);
                  if (sq == PASS) {
                    if (ob.has_moves() || !ob.passed().has_moves())
                      throw std::runtime_error("illegal pass in openings file");
                    ob = ob.passed();
                  } else if (sq != NOMOVE && (ob.moves() & square_bb(sq))) {
                    ob = ob.play(sq);
                  } else {
                    throw std::runtime_error("illegal opening move '" + mv + "'");
                  }
                  stm ^= 1u;
                  ++ply;
                };
                apply_mv(op_tok);
                std::string mv;
                while (ls >> mv)
                  apply_mv(mv);
              }
              if (!game_status(ob).terminal())
                openings.push_back({ob, stm, ply});
            }
            if (openings.empty())
              throw std::runtime_error("openings file contains no playable positions");
          } catch (const std::exception &e) {
            out_ << "info error: " << e.what() << "\n";
            return;
          }
        }

        SelfplayConfig config;
        config.simulations        = sims;
        config.fast_simulations   = fast_sims;
        config.full_search_prob   = full_search_prob;
        config.batch_size         = batch_size;
        config.seed               = seed;
        config.tree_bytes         = static_cast<std::size_t>(options_.mcts_hash_mib) * 1024 * 1024;
        config.adjudicate_empties = static_cast<std::uint8_t>(adjudicate_empties);
        config.prune_policy       = prune_policy;

        ReplayResumeInfo resume_info;
        if (resume) {
          try {
            resume_info = inspect_replay_file(output_file);
          } catch (const std::exception &e) {
            out_ << "info error: cannot resume '" << output_file << "': " << e.what() << "\n";
            return;
          }
          if (resume_info.truncated_bytes > 0) {
            std::error_code ec;
            std::filesystem::resize_file(output_file, resume_info.valid_bytes, ec);
            if (ec) {
              out_ << "info error: cannot trim incomplete trailing bytes from '" << output_file << "': " << ec.message()
                   << "\n";
              return;
            }
          }
          if (resume_info.complete_games > 0 || resume_info.truncated_bytes > 0) {
            out_ << "info string datagen resume: verified " << resume_info.complete_games << " games ("
                 << grouped_count(std::to_string(resume_info.complete_samples)) << " samples) in '" << output_file
                 << "'";
            if (resume_info.truncated_bytes > 0)
              out_ << " (trimmed " << resume_info.truncated_bytes << " incomplete trailing bytes)";
            out_ << "\n";
          } else {
            out_ << "info string datagen resume: '" << output_file << "' has no existing games; starting from 0\n";
          }
          if (resume_info.complete_games >= games) {
            out_ << "info string datagen complete (already up to date): " << resume_info.complete_games << "/" << games
                 << " games | " << grouped_count(std::to_string(resume_info.complete_samples)) << " samples -> "
                 << output_file << "\n";
            return;
          }
        }

        const bool is_onnx = (neural_ != nullptr && !options_.eval_file.empty() &&
                              dynamic_cast<const NeuralEvaluator *>(neural_.get()) != nullptr);
        const bool use_coreml_batcher =
                (is_onnx && allow_coreml && std::string_view(neural_backend()) == "onnx-coreml");
        const bool per_thread_onnx = (is_onnx && !use_coreml_batcher);

        std::shared_ptr<Evaluator> eval_backend;
        if (neural_) {
          eval_backend = neural_;
          int        coreml_batch = 0;
          const auto min_sims     = fast_sims && full_search_prob < 1.0 ? fast_sims : sims;
          if (use_coreml_batcher && games - resume_info.complete_games >= 256 && threads >= 8 &&
              std::min(batch_size, min_sims) >= 12) {
            constexpr int chunk = 48;
            try {
              auto fixed = std::make_shared<NeuralEvaluator>(options_.eval_file, true, true, chunk);
              if (fixed->description() != neural_->description())
                throw std::runtime_error("EvalFile changed after it was loaded");
              eval_backend = std::move(fixed);
              coreml_batch = chunk;
            } catch (const std::exception &e) {
              out_ << "info string datagen CoreML specialization unavailable: " << e.what() << "\n";
            }
          }
          out_ << "info string datagen using trained evaluator: " << eval_backend->description();
          if (coreml_batch)
            out_ << " (central CoreML fixed batch " << coreml_batch << ")";
          else if (use_coreml_batcher)
            out_ << " (central CoreML batcher)";
          else if (per_thread_onnx)
            out_ << " (per-thread onnx-cpu)";
          out_ << "\n";
        } else {
          auto gen0_net = std::make_shared<NativeNeuralNet>();
          eval_backend  = std::make_shared<NativeNeuralEvaluator>(gen0_net, true);
          out_ << "info string datagen using gen-0 evaluator (random initialization)\n";
        }

        const std::uint64_t resumed_games   = resume_info.complete_games;
        const std::uint64_t resumed_samples = resume_info.complete_samples;
        const std::uint64_t remaining_games = games - resumed_games;

        out_ << "info string datagen starting: games=" << games
             << (resumed_games > 0 ? " (resume from " + std::to_string(resumed_games) + ")" : "") << " sims=" << sims
             << " fast_sims=" << fast_sims << " full_prob=" << full_search_prob << " adjudicate=" << adjudicate_empties
             << " prune=" << (prune_policy ? "on" : "off")
             << (!openings.empty() ? (" openings=" + std::to_string(openings.size()) +
                                      " (prob=" + std::to_string(opening_prob) + ")")
                                   : "")
             << " threads=" << threads << " batch=" << batch_size << " cache=" << cache_mib
             << " MiB output=" << output_file << "\n";
        flush_output();

        const auto open_mode =
                std::ios::binary | ((resume && resume_info.valid_bytes > 0) ? std::ios::app : std::ios::trunc);
        std::ofstream out_file(output_file, open_mode);
        if (!out_file) {
          out_ << "info error: cannot open output file '" << output_file << "'\n";
          return;
        }

        ScopedDatagenSigint                                sigint_guard;
        std::mutex                                         file_mutex;
        std::atomic<bool>                                  stop_workers{false};
        std::atomic<std::uint64_t>                         game_counter{resumed_games};
        std::atomic<std::uint64_t>                         total_samples{resumed_samples};
        std::atomic<std::uint64_t>                         cache_hits{0};
        std::atomic<std::uint64_t>                         cache_misses{0};
        std::uint64_t                                      next_game_to_write = resumed_games;
        std::map<std::uint64_t, std::vector<ReplayRecord>> pending;
        const auto                                         start_time      = Clock::now();
        auto                                               last_print_time = start_time;

        const std::uint64_t print_interval = (remaining_games <= 20) ? 1
                                             : (remaining_games <= 100)
                                                     ? 5
                                                     : std::max<std::uint64_t>(10, remaining_games / 50);

        std::vector<std::thread> workers;
        workers.reserve(threads);
        SharedEvalCache                 shared_cache(static_cast<std::size_t>(cache_mib) * 1024 * 1024);
        std::unique_ptr<CentralBatcher> central_batcher;
        if (use_coreml_batcher)
          central_batcher = std::make_unique<CentralBatcher>(*eval_backend, kNeuralMaxBatch);

        for (std::uint32_t t = 0; t < threads; ++t) {
          workers.emplace_back([&]() {
            std::unique_ptr<NeuralEvaluator>    local_onnx;
            std::unique_ptr<CentralBatchClient> batch_client;
            Evaluator                          *thread_backend = eval_backend.get();
            if (central_batcher) {
              batch_client   = std::make_unique<CentralBatchClient>(*central_batcher);
              thread_backend = batch_client.get();
            } else if (per_thread_onnx) {
              try {
                local_onnx     = std::make_unique<NeuralEvaluator>(options_.eval_file, true, false);
                thread_backend = local_onnx.get();
              } catch (...) {
                thread_backend = eval_backend.get();
              }
            }
            SharedCachedEvaluator cached(*thread_backend, shared_cache);
            while (!g_datagen_interrupted && !stop_workers.load(std::memory_order_relaxed)) {
              const std::uint64_t g = game_counter.fetch_add(1);
              if (g >= games)
                break;

              std::vector<ReplayRecord> records;
              try {
                Board         start_board = Board::start();
                std::uint8_t  start_stm   = 0;
                std::uint16_t start_ply   = 0;
                if (!openings.empty()) {
                  const std::uint64_t h = hash_board(g + 1, seed);
                  if ((h & 0xFFFFULL) < static_cast<std::uint64_t>(opening_prob * 65536.0)) {
                    const auto &op = openings[(h >> 16) % openings.size()];
                    start_board    = op.board;
                    start_stm      = op.stm;
                    start_ply      = op.ply;
                  }
                }
                records = selfplay_game(g, cached, config, start_board, start_stm, start_ply);
              } catch (const std::exception &e) {
                stop_workers.store(true, std::memory_order_relaxed);
                const std::lock_guard lock(output_mutex_);
                std::cout << "info string datagen game " << g << " error: " << e.what() << "\n" << std::flush;
                break;
              }

              {
                std::lock_guard lock(file_mutex);
                pending.emplace(g, std::move(records));
                bool wrote_any = false;
                while (!pending.empty() && pending.begin()->first == next_game_to_write) {
                  auto it = pending.begin();
                  for (const auto &r: it->second)
                    write_replay_record(out_file, r);
                  wrote_any = true;
                  total_samples.fetch_add(it->second.size());
                  pending.erase(it);
                  ++next_game_to_write;

                  const auto session_games = next_game_to_write - resumed_games;
                  const bool should_print  = (session_games == 1) || (next_game_to_write == games) ||
                                             (session_games % print_interval == 0) ||
                                             (us_since(last_print_time) >= 1'000'000);

                  if (should_print) {
                    last_print_time            = Clock::now();
                    const auto   session_samps = total_samples.load() - resumed_samples;
                    const double elapsed_us    = us_since(start_time);
                    const double elapsed_s     = elapsed_us / 1e6;
                    const double gps           = elapsed_us > 0 ? session_games * 1e6 / elapsed_us : 0.0;
                    const double sps           = elapsed_us > 0 ? session_samps * 1e6 / elapsed_us : 0.0;
                    const double pct   = 100.0 * static_cast<double>(next_game_to_write) / static_cast<double>(games);
                    const double eta_s = gps > 0 ? (games - next_game_to_write) / gps : 0.0;

                    const std::lock_guard out_lock(output_mutex_);
                    std::cout << "info string datagen progress: " << next_game_to_write << "/" << games << " games ("
                              << std::fixed << std::setprecision(1) << pct << "%) | "
                              << grouped_count(std::to_string(total_samples.load())) << " samples | " << std::fixed
                              << std::setprecision(1) << gps << " games/s | " << std::setprecision(0) << sps
                              << " pos/s | "
                              << "elapsed: " << format_duration(elapsed_s) << " | "
                              << "ETA: " << format_duration(eta_s) << "\n"
                              << std::flush;
                  }
                }
                if (wrote_any)
                  out_file.flush();
              }
            }
          });
        }

        for (auto &w: workers)
          w.join();
        out_file.flush();
        out_file.close();

        cache_hits.store(shared_cache.hits.load(std::memory_order_relaxed));
        cache_misses.store(shared_cache.misses.load(std::memory_order_relaxed));

        const auto   session_games   = next_game_to_write - resumed_games;
        const auto   session_samples = total_samples.load() - resumed_samples;
        const double elapsed_us      = us_since(start_time);
        const double elapsed_s       = elapsed_us / 1e6;
        const double gps             = elapsed_us > 0 ? session_games * 1e6 / elapsed_us : 0.0;
        const double avg_plies =
                next_game_to_write > 0 ? static_cast<double>(total_samples.load()) / next_game_to_write : 0.0;
        const double pct      = 100.0 * static_cast<double>(next_game_to_write) / static_cast<double>(games);
        const auto   hits     = cache_hits.load();
        const auto   misses   = cache_misses.load();
        const auto   probes   = hits + misses;
        const double hit_rate = probes ? 100.0 * static_cast<double>(hits) / static_cast<double>(probes) : 0.0;

        if (next_game_to_write == games) {
          out_ << "info string datagen complete: " << next_game_to_write << "/" << games << " games (100.0%) | "
               << grouped_count(std::to_string(total_samples.load())) << " samples (avg " << std::fixed
               << std::setprecision(1) << avg_plies << " moves/game) | " << std::setprecision(1) << gps
               << " games/s | cache: " << hits << " hits, " << misses << " misses (" << hit_rate
               << "%) | time: " << format_duration(elapsed_s) << " -> " << output_file << "\n";
        } else {
          out_ << "info string datagen interrupted: saved " << next_game_to_write << "/" << games << " games ("
               << std::fixed << std::setprecision(1) << pct << "%) | "
               << grouped_count(std::to_string(total_samples.load())) << " samples (+" << session_games << " games, +"
               << grouped_count(std::to_string(session_samples)) << " samples) | " << std::setprecision(1) << gps
               << " games/s | cache: " << hits << " hits, " << misses << " misses (" << hit_rate
               << "%) | time: " << format_duration(elapsed_s) << " -> " << output_file
               << " (run again with 'resume' to continue)\n";
        }
      }

      void cmd_train(std::istringstream &is) {
        if (options_.rule != Rule::Othello) {
          out_ << "info error: train supports Rule=Othello only\n";
          return;
        }

        PipelineConfig config;
        config.num_workers             = 4;
        config.target_steps            = 0;
        config.batch_size              = 64;
        config.checkpoint_every        = 0;
        config.warmup_games            = 10;
        config.output_file             = "model.bin";
        config.optimizer.learning_rate = 0.01f;
        config.selfplay.simulations    = 64;
        config.selfplay.seed           = 20260909;

        bool        steps_specified  = false;
        bool        epochs_specified = false;
        std::string tok;
        while (is >> tok) {
          if (tok == "data" || tok == "file" || tok == "dataset" || tok == "-d") {
            if (!(is >> config.dataset_file) || config.dataset_file.empty()) {
              out_ << "info error: invalid data file path\n";
              return;
            }
          } else if (tok == "steps" || tok == "-n") {
            if (!(is >> config.target_steps) || config.target_steps == 0) {
              out_ << "info error: invalid steps count\n";
              return;
            }
            if (epochs_specified) {
              out_ << "info error: use either steps or epoch, not both\n";
              return;
            }
            steps_specified = true;
          } else if (tok == "epoch" || tok == "epochs") {
            if (!(is >> config.target_epochs) || config.target_epochs == 0) {
              out_ << "info error: invalid epoch count\n";
              return;
            }
            if (steps_specified) {
              out_ << "info error: use either steps or epoch, not both\n";
              return;
            }
            epochs_specified = true;
          } else if (tok == "batch" || tok == "-b") {
            if (!(is >> config.batch_size) || config.batch_size == 0) {
              out_ << "info error: invalid batch size\n";
              return;
            }
          } else if (tok == "lr") {
            if (!(is >> config.optimizer.learning_rate) || config.optimizer.learning_rate <= 0.0f) {
              out_ << "info error: invalid learning rate\n";
              return;
            }
          } else if (tok == "output" || tok == "-o") {
            if (!(is >> config.output_file) || config.output_file.empty()) {
              out_ << "info error: invalid output path\n";
              return;
            }
          } else if (tok == "init" || tok == "-i") {
            if (!(is >> config.init_checkpoint) || config.init_checkpoint.empty()) {
              out_ << "info error: invalid init checkpoint\n";
              return;
            }
          } else if (tok == "workers" || tok == "threads" || tok == "-t") {
            if (!(is >> config.num_workers) || config.num_workers == 0) {
              out_ << "info error: invalid workers count\n";
              return;
            }
          } else if (tok == "sims" || tok == "-s") {
            if (!(is >> config.selfplay.simulations) || config.selfplay.simulations == 0) {
              out_ << "info error: invalid sims count\n";
              return;
            }
          } else if (tok == "warmup") {
            if (!(is >> config.warmup_games)) {
              out_ << "info error: invalid warmup games count\n";
              return;
            }
          } else if (tok == "checkpoint") {
            if (!(is >> config.checkpoint_every)) {
              out_ << "info error: invalid checkpoint interval\n";
              return;
            }
          } else {
            try {
              std::size_t pos = 0;
              const auto  val = std::stoull(tok, &pos);
              if (pos == tok.size() && val > 0) {
                config.target_steps = val;
              } else {
                out_ << "info error: unexpected train argument '" << tok << "'\n";
                return;
              }
            } catch (...) {
              out_ << "info error: unexpected train argument '" << tok << "'\n";
              return;
            }
          }
        }

        const bool is_offline = !config.dataset_file.empty();
        if (epochs_specified && !is_offline) {
          out_ << "info error: epoch requires an offline data file\n";
          return;
        }
        if (is_offline) {
          if (!std::filesystem::exists(config.dataset_file)) {
            out_ << "info error: dataset file not found: '" << config.dataset_file << "'\n";
            out_ << "info string hint: generate data first using 'datagen output " << config.dataset_file
                 << "' or specify an existing .bin dataset file.\n";
            return;
          }
        }
        if (!config.init_checkpoint.empty() && !std::filesystem::exists(config.init_checkpoint)) {
          out_ << "info error: init checkpoint file not found: '" << config.init_checkpoint << "'\n";
          return;
        }

        if (config.target_steps == 0)
          config.target_steps = is_offline ? 500 : 1000;

        if (is_offline) {
          out_ << "info string train mode: offline dataset (" << config.dataset_file << ")\n";
        } else {
          out_ << "info string train mode: online AlphaZero self-play (workers=" << config.num_workers
               << " sims=" << config.selfplay.simulations << ")\n";
        }
        out_ << "info string train starting: ";
        if (epochs_specified)
          out_ << "epochs=" << config.target_epochs << " ";
        else
          out_ << "steps=" << config.target_steps << " ";
        out_ << "batch=" << config.batch_size << " lr=" << config.optimizer.learning_rate
             << " output=" << config.output_file << "\n";
        flush_output();

        std::chrono::steady_clock::time_point last_print = Clock::now();
        StepMetrics                           last_metrics;

        auto progress_callback = [&](const StepMetrics &m) {
          last_metrics                     = m;
          const std::uint64_t step_idx     = m.step;
          const bool          should_print = (step_idx == 1) || (step_idx == m.target_steps) || (step_idx % 10 == 0) ||
                                             (us_since(last_print) >= 1'000'000);
          if (!should_print)
            return;
          last_print       = Clock::now();
          const double pct = m.target_steps > 0
                                     ? 100.0 * static_cast<double>(step_idx) / static_cast<double>(m.target_steps)
                                     : 0.0;

          const std::lock_guard lock(output_mutex_);
          std::cout << "info string train progress: step " << step_idx << "/" << m.target_steps << " (" << std::fixed
                    << std::setprecision(1) << pct << "%) | "
                    << "loss: " << std::setprecision(4) << m.total_loss << " (pol: " << m.policy_loss
                    << ", val: " << m.value_loss << ") | "
                    << "grad_norm: " << m.grad_norm << " | ";
          if (m.games_completed > 0) {
            std::cout << "games: " << m.games_completed << " | "
                      << "buf: " << m.buffer_size << " | ";
          }
          std::cout << std::fixed << std::setprecision(1) << m.steps_per_sec << " step/s | "
                    << "elapsed: " << format_duration(m.elapsed_sec) << " | "
                    << "ETA: " << format_duration(m.eta_sec) << "\n"
                    << std::flush;
        };

        try {
          AlphaZeroTrainer trainer(config);
          trainer.run(progress_callback);

          const std::lock_guard lock(output_mutex_);
          std::cout << "info string train complete: " << last_metrics.step << "/" << last_metrics.target_steps
                    << " steps (100.0%) | "
                    << "final loss: " << std::fixed << std::setprecision(4) << last_metrics.total_loss
                    << " (pol: " << last_metrics.policy_loss << ", val: " << last_metrics.value_loss << ") | "
                    << std::setprecision(1) << last_metrics.steps_per_sec << " step/s | "
                    << "time: " << format_duration(last_metrics.elapsed_sec) << " -> " << config.output_file << "\n"
                    << std::flush;

          neural_ = std::make_shared<NativeNeuralEvaluator>(trainer.net(), true);
          std::cout << "info string active evaluator updated to trained model (" << trainer.net()->training_steps()
                    << " steps)\n"
                    << std::flush;
        } catch (const std::exception &e) {
          const std::lock_guard lock(output_mutex_);
          std::cout << "info error: train failed: " << e.what() << "\n" << std::flush;
        }
      }

      void cmd_value() {
        if (options_.rule != Rule::Othello) {
          out_ << "info error: value supports Rule=Othello only\n";
          return;
        }

        board_.print(stm_, out_);

        Evaluation eval{};
        if (neural_) {
          try {
            neural_->evaluate(std::span(&board_, 1), std::span(&eval, 1), std::stop_token{});
          } catch (const std::exception &e) {
            out_ << "info error: evaluator failed: " << e.what() << '\n';
            return;
          }
        }

        MctsResult       search_result{};
        const bool       has_search_result = search_.last_result(board_, search_result);
        const double     mover_val         = eval.value;
        const double     mover_score       = (mover_val + 1.0) * 50.0;
        const double     black_val         = (stm_ == Color::Black) ? mover_val : -mover_val;
        const double     black_score       = (black_val + 1.0) * 50.0;
        const double     white_score       = 100.0 - black_score;
        const GameStatus status            = game_status(board_);
        int              exact_outcome     = status.terminal() ? status.value : 2;
        if (!status.terminal() && 64 - board_.count() <= kEndgameMaxEmpties)
          exact_outcome = solve_exact_wld(board_, 64 - board_.count());
        out_ << "Evaluator: " << (neural_ ? neural_->description() : "uniform (no network loaded)") << '\n';
        out_ << "WDL value (mover): " << std::showpos << std::fixed << std::setprecision(4) << mover_val
             << std::noshowpos << " | Expected score: " << std::fixed << std::setprecision(2) << mover_score << "%\n";
        if (exact_outcome == 2) {
          out_ << "Draw probability: unavailable (scalar WDL head)\n";
        } else {
          out_ << "Exact W/D/L (mover): "
               << (exact_outcome > 0   ? "100/0/0"
                   : exact_outcome < 0 ? "0/0/100"
                                       : "0/100/0")
               << "%\n";
        }
        out_ << "Disc margin (mover): " << std::showpos << std::fixed << std::setprecision(4) << eval.margin
             << std::noshowpos << '\n';
        if (has_search_result) {
          out_ << "Search: " << search_result.simulations << " nodes | Q " << std::showpos << std::fixed
               << std::setprecision(4) << search_result.value << std::noshowpos
               << " (margin-blended; draw probability unavailable)\n";
        }
        out_ << "Perspective: Black: " << std::showpos << std::fixed << std::setprecision(4) << black_val
             << std::noshowpos << " (expected score " << std::fixed << std::setprecision(2) << black_score
             << "%) | White: " << std::showpos << std::fixed << std::setprecision(4) << -black_val << std::noshowpos
             << " (expected score " << std::fixed << std::setprecision(2) << white_score << "%)\n";

        if (status.terminal()) {
          const Bitboard black       = (stm_ == Color::Black) ? board_.player : board_.opponent;
          const Bitboard white       = (stm_ == Color::Black) ? board_.opponent : board_.player;
          const int      black_count = popcount(black);
          const int      white_count = popcount(white);
          out_ << "Status: Terminal (Game Over) | Outcome: ";
          if (black_count > white_count)
            out_ << "Black wins (" << black_count << " - " << white_count << ")\n";
          else if (white_count > black_count)
            out_ << "White wins (" << white_count << " - " << black_count << ")\n";
          else
            out_ << "Draw (" << black_count << " - " << white_count << ")\n";
        } else {
          const int empties = 64 - board_.count();
          if (empties <= kEndgameMaxEmpties) {
            const int outcome = exact_outcome;
            out_ << "Endgame solver (depth " << empties << "): "
                 << (outcome > 0   ? "Mover Win (+1)"
                     : outcome < 0 ? "Mover Loss (-1)"
                                   : "Draw (0)")
                 << '\n';
          }
        }
      }

      void cmd_policy() {
        if (options_.rule != Rule::Othello) {
          out_ << "info error: policy supports Rule=Othello only\n";
          return;
        }

        Evaluation eval{};
        if (neural_) {
          try {
            neural_->evaluate(std::span(&board_, 1), std::span(&eval, 1), std::stop_token{});
          } catch (const std::exception &e) {
            out_ << "info error: evaluator failed: " << e.what() << '\n';
            return;
          }
        }

        const GameStatus status        = game_status(board_);
        int              exact_outcome = status.terminal() ? status.value : 2;
        if (!status.terminal() && 64 - board_.count() <= kEndgameMaxEmpties)
          exact_outcome = solve_exact_wld(board_, 64 - board_.count());
        std::array<Square, kPolicySize> actions;
        int                             n     = 0;
        auto                            moves = status.moves;
        while (moves)
          actions[n++] = pop_lsb(moves);
        if (status.forced_pass)
          actions[n++] = PASS;

        MctsResult                             search_result{};
        const bool                             has_search_result = search_.last_result(board_, search_result);
        std::array<double, kPolicySize>        probs{};
        std::array<std::uint64_t, kPolicySize> visits{};
        std::array<double, kPolicySize>        q_values{};
        std::array<float, kPolicySize>         search_priors{};
        std::uint64_t                          total_visits = 0;
        double                                 total_prior  = 0.0;
        if (has_search_result) {
          for (int i = 0; i < search_result.action_count; ++i) {
            const auto &action           = search_result.actions[i];
            visits[action.action]        = action.visits;
            q_values[action.action]      = action.value;
            search_priors[action.action] = action.prior;
            total_visits += action.visits;
            total_prior += action.prior;
          }
        }
        if (has_search_result && total_visits > 0) {
          for (int i = 0; i < n; ++i)
            probs[actions[i]] = static_cast<double>(visits[actions[i]]) / total_visits;
        } else if (has_search_result && total_prior > 0.0) {
          for (int i = 0; i < n; ++i)
            probs[actions[i]] = search_priors[actions[i]] / total_prior;
        } else if (n > 0) {
          float max_logit = eval.logits[actions[0]];
          for (int i = 1; i < n; ++i)
            max_logit = std::max(max_logit, eval.logits[actions[i]]);
          double sum_exp = 0.0;
          for (int i = 0; i < n; ++i) {
            probs[actions[i]] = std::exp(static_cast<double>(eval.logits[actions[i]]) - max_logit);
            sum_exp += probs[actions[i]];
          }
          const double inv_sum = 1.0 / sum_exp;
          for (int i = 0; i < n; ++i)
            probs[actions[i]] *= inv_sum;
        }

        const Bitboard black = (stm_ == Color::Black) ? board_.player : board_.opponent;
        const Bitboard white = (stm_ == Color::Black) ? board_.opponent : board_.player;

        out_ << "         a       b       c       d       e       f       g       h\n";
        out_ << "     +-------+-------+-------+-------+-------+-------+-------+-------+\n";

        constexpr const char *kEmptyRow = "     |       |       |       |       |       |       |       |       |\n";

        for (int rank = 0; rank < 8; ++rank) {
          out_ << kEmptyRow;

          out_ << "  " << (rank + 1) << "  |";
          for (int file = 0; file < 8; ++file) {
            const Square   sq = rank * 8 + file;
            const Bitboard bb = square_bb(sq);
            if (black & bb) {
              out_ << "   X   |";
            } else if (white & bb) {
              out_ << "   O   |";
            } else if (status.moves & bb) {
              const double       pct = probs[sq] * 100.0;
              std::ostringstream cell;
              if (pct >= 99.95) {
                cell << " 100%  ";
              } else if (pct >= 10.0) {
                cell << ' ' << std::fixed << std::setprecision(1) << pct << "% ";
              } else if (pct >= 0.05) {
                cell << "  " << std::fixed << std::setprecision(1) << pct << "% ";
              } else if (pct > 0.0) {
                cell << " <0.1% ";
              } else {
                cell << "  0.0% ";
              }
              out_ << cell.str() << '|';
            } else {
              out_ << "   .   |";
            }
          }
          out_ << "  " << (rank + 1) << '\n';
          out_ << kEmptyRow;
          out_ << "     +-------+-------+-------+-------+-------+-------+-------+-------+\n";
        }
        out_ << "         a       b       c       d       e       f       g       h\n";

        const double mover_val   = eval.value;
        const double mover_score = (mover_val + 1.0) * 50.0;
        const double black_val   = (stm_ == Color::Black) ? mover_val : -mover_val;
        const double black_score = (black_val + 1.0) * 50.0;
        const double white_score = 100.0 - black_score;

        out_ << "\nEvaluator: " << (neural_ ? neural_->description() : "uniform (no network loaded)") << '\n';
        out_ << "Side to move: " << (stm_ == Color::Black ? "Black (X)" : "White (O)")
             << " | Discs: X=" << popcount(black) << " O=" << popcount(white)
             << " | Legal moves: " << popcount(status.moves) << '\n';
        out_ << "WDL value (mover): " << std::showpos << std::fixed << std::setprecision(4) << mover_val
             << std::noshowpos << " | Expected score: " << std::fixed << std::setprecision(2) << mover_score << "%\n";
        if (exact_outcome == 2) {
          out_ << "Draw probability: unavailable (scalar WDL head)\n";
        } else {
          out_ << "Exact W/D/L (mover): "
               << (exact_outcome > 0   ? "100/0/0"
                   : exact_outcome < 0 ? "0/0/100"
                                       : "0/100/0")
               << "%\n";
        }
        out_ << "Disc margin (mover): " << std::showpos << std::fixed << std::setprecision(4) << eval.margin
             << std::noshowpos << '\n';
        const bool has_visit_policy = has_search_result && total_visits > 0;
        out_ << "Policy source: " << (has_visit_policy ? "search visits" : "network priors");
        if (has_search_result)
          out_ << " (" << search_result.simulations << " nodes)";
        out_ << '\n';
        if (has_search_result) {
          out_ << "Search Q (mover): " << std::showpos << std::fixed << std::setprecision(4) << search_result.value
               << std::noshowpos << " (margin-blended; draw probability unavailable)\n";
        }
        out_ << "Perspective expected score: Black " << std::fixed << std::setprecision(2) << black_score
             << "% | White " << white_score << "%\n";
        if (status.terminal()) {
          const int black_count = popcount(black);
          const int white_count = popcount(white);
          out_ << "Status: Terminal (Game Over) | Outcome: ";
          if (black_count > white_count)
            out_ << "Black wins (" << black_count << " - " << white_count << ")\n";
          else if (white_count > black_count)
            out_ << "White wins (" << white_count << " - " << black_count << ")\n";
          else
            out_ << "Draw (" << black_count << " - " << white_count << ")\n";
        } else if (status.forced_pass) {
          out_ << "Legal moves policy ranking:\n";
          out_ << "  #1  pass: 100.0% (forced pass, logit: " << std::showpos << std::fixed << std::setprecision(3)
               << eval.logits[PASS] << std::noshowpos << ")\n";
        } else if (n > 0) {
          struct ActionPolicy {
            Square        action;
            double        prob;
            float         logit;
            std::uint64_t visits;
            double        q;
            float         prior;
          };
          std::vector<ActionPolicy> sorted;
          sorted.reserve(n);
          for (int i = 0; i < n; ++i) {
            sorted.push_back({actions[i], probs[actions[i]], eval.logits[actions[i]], visits[actions[i]],
                              q_values[actions[i]], search_priors[actions[i]]});
          }
          std::sort(sorted.begin(), sorted.end(), [](const ActionPolicy &a, const ActionPolicy &b) {
            if (std::abs(a.prob - b.prob) > 1e-7)
              return a.prob > b.prob;
            return a.action < b.action;
          });

          out_ << "Legal moves policy ranking:\n";
          for (std::size_t i = 0; i < sorted.size(); ++i) {
            const auto  &ap  = sorted[i];
            const double pct = ap.prob * 100.0;
            out_ << "  #" << std::left << std::setw(2) << (i + 1) << " " << std::setw(4) << square_to_string(ap.action)
                 << ": " << std::right << std::fixed << std::setprecision(1) << std::setw(5) << pct << "%";
            if (has_search_result)
              out_ << " (N=" << ap.visits << ", Q=" << std::showpos << std::fixed << std::setprecision(3) << ap.q
                   << std::noshowpos << ", prior=" << std::fixed << std::setprecision(1) << ap.prior * 100.0 << "%)";
            out_ << "  (logit: " << std::showpos << std::fixed << std::setprecision(3) << ap.logit << std::noshowpos
                 << ")\n";
          }
        }
      }

      void cmd_bench(std::istringstream &is) {
        int maxd = 11;
        is >> maxd;
        const Board start = Board::start();
        out_ << "depth            nodes        time(s)             nps\n"
             << "---------------------------------------------------------\n";
        for (int d = 1; d <= maxd; ++d) {
          const auto          t0         = Clock::now();
          const std::uint64_t n          = perft(start, d, options_.rule);
          const double        elapsed_us = us_since(t0);
          out_.width(5);
          out_ << d << ' ';
          out_.width(16);
          out_ << n << ' ';
          out_.width(14);
          out_ << time_string(elapsed_us) << ' ';
          out_.width(15);
          out_ << nps_string(n, elapsed_us) << '\n';
        }
      }

      void cmd_test() {
        out_ << "output formatting self-test ... " << std::flush;
        if (grouped_count("0") != "0" || grouped_count("1") != "1" || grouped_count("999") != "999" ||
            grouped_count("1000") != "1,000" || grouped_count("999999") != "999,999" ||
            grouped_count("1000000") != "1,000,000" ||
            grouped_count("18446744073709551615") != "18,446,744,073,709,551,615" ||
            grouped_count(nps_string(1, 0)) != "inf" || grouped_count(nps_string(1234567, 1'000'000)) != "1,234,567") {
          out_ << "FAILED\n";
          return;
        }
        out_ << "ok\n";

        out_ << "microsecond timing self-test ... " << std::flush;
        if (time_string(0) != "0.000000000" || time_string(0.125) != "0.000000125" ||
            time_string(1234.5) != "0.001234500" || time_string(1'000'000) != "1.000000000" ||
            nps_string(1, 0.5) != "2000000" || nps_string(1000, 250) != "4000000" || nps_string(1, 3) != "333333" ||
            nps_string(0, 10) != "0" || nps_string(1, -1) != "inf") {
          out_ << "FAILED\n";
          return;
        }
        out_ << "ok\n";

        out_ << "movegen self-test (" << movegen_backend() << ") ... " << std::flush;
        if (!movegen_selftest()) {
          out_ << "FAILED\n";
          return;
        }
        out_ << "ok\n";

        out_ << "Othello game self-test ... " << std::flush;
        if (!game_selftest()) {
          out_ << "FAILED\n";
          return;
        }
        out_ << "ok\n";
        out_ << "endgame solver self-test ... " << std::flush;
        if (!endgame_selftest()) {
          out_ << "FAILED\n";
          return;
        }
        out_ << "ok\n";
        out_ << "PUCT core self-test ... " << std::flush;
        if (!mcts_selftest()) {
          out_ << "FAILED\n";
          return;
        }
        out_ << "ok\n";

        out_ << "neural encoding self-test ... ";
        if (!neural_selftest()) {
          out_ << "FAILED\n";
          return;
        }
        out_ << "ok\n";
        out_ << "native neural network self-test ... ";
        if (!nn_selftest()) {
          out_ << "FAILED\n";
          return;
        }
        out_ << "ok\n";
        out_ << "alpha-zero training self-test ... ";
        if (!train_selftest()) {
          out_ << "FAILED\n";
          return;
        }
        out_ << "ok\n";
        out_ << "self-play/replay self-test ... ";
        if (!selfplay_selftest()) {
          out_ << "FAILED\n";
          return;
        }
        out_ << "ok\n";
        out_ << "search controller self-test ... ";
        if (!search_controller_selftest()) {
          out_ << "FAILED\n";
          return;
        }
        out_ << "ok\n";

        constexpr std::array<std::uint64_t, 9> known{0, 4, 12, 56, 244, 1396, 8200, 55092, 390216};
        const Board                            start  = Board::start();
        bool                                   all_ok = true;
        for (int d = 1; d <= 8; ++d) {
          const std::uint64_t got = perft(start, d, Rule::Othello);
          const bool          ok  = (got == known[static_cast<std::size_t>(d)]);
          all_ok                  = all_ok && ok;
          out_ << "perft(" << d << ") = " << got << (ok ? "  ok\n" : "  MISMATCH\n");
        }

        PerftTT    tt(64);
        const bool cache_ok = (perft(start, 8, Rule::Othello) == perft_cached(start, 8, tt, Rule::Othello));
        all_ok              = all_ok && cache_ok;
        out_ << "cache consistency perft(8): " << (cache_ok ? "ok" : "MISMATCH") << '\n';

        const Board         asym   = Board::start().play(parse_square("d3")).play(parse_square("c3"));
        const std::uint64_t base   = perft(asym, 6, Rule::Othello);
        bool                sym_ok = true;
        for (int s = 0; s < 8; ++s)
          sym_ok = sym_ok && (perft(asym.symmetry(s), 6, Rule::Othello) == base);
        PerftTT    tt2(64);
        const bool symcache_ok = (perft_cached(asym, 7, tt2, Rule::Othello) == perft(asym, 7, Rule::Othello));
        all_ok                 = all_ok && sym_ok && symcache_ok;
        out_ << "symmetry invariance perft(6): " << (sym_ok ? "ok" : "MISMATCH") << '\n'
             << "symmetry cache perft(7): " << (symcache_ok ? "ok" : "MISMATCH") << '\n';

        struct PerftCase {
          Board         board;
          std::uint64_t othello;
          std::uint64_t reversi;
        };
        constexpr std::array<PerftCase, 9> positions{{
                {{240652910592ULL, 370411524ULL}, 54185, 54185},
                {{141013910561792ULL, 2314885659704166404ULL}, 431432, 431432},
                {{8024582863072280ULL, 2314986746359087110ULL}, 142630, 142630},
                {{643436922635553823ULL, 16289534172264902688ULL}, 13878, 13878},
                {{4449989296128ULL, 69362253824ULL}, 75504, 75504},
                {{71057083469824ULL, 9594459700723712ULL}, 526743, 526743},
                {{76082365011218696ULL, 1166769015944912944ULL}, 346517, 346517},
                {{80817503139037048ULL, 3486033126843646080ULL}, 9043, 9028},
                {{2455651727219126272ULL, 576743339727456007ULL}, 1825, 0},
        }};
        PerftTT                            regression_tt(1);
        bool                               positions_ok = true;
        for (const auto &position: positions) {
          for (const Rule rule: {Rule::Othello, Rule::Reversi}) {
            regression_tt.clear();
            const auto expected = rule == Rule::Othello ? position.othello : position.reversi;
            for (int symmetry = 0; symmetry < 8; ++symmetry) {
              const Board board  = position.board.symmetry(symmetry);
              const auto  plain  = perft(board, 5, rule);
              const auto  cached = perft_cached(board, 5, regression_tt, rule);
              positions_ok       = (plain == expected && cached == expected) && positions_ok;
            }
          }
        }
        all_ok = all_ok && positions_ok;
        out_ << "multi-position perft(5), both rules, symmetry and 1 MiB cache: " << (positions_ok ? "ok" : "MISMATCH")
             << '\n';

        std::uint64_t s   = 0x9E3779B97F4A7C15ULL;
        const auto    rnd = [&s]() noexcept {
          s ^= s << 13;
          s ^= s >> 7;
          s ^= s << 17;
          return s;
        };
        bool rule_tested = false;
        for (int game = 0; game < 6000 && !rule_tested; ++game) {
          Board b = Board::start();
          for (int ply = 0; ply < 70; ++ply) {
            Bitboard m = b.moves();
            if (!m) {
              if (b.passed().has_moves()) {
                const std::uint64_t oth = perft(b, 2, Rule::Othello);
                const std::uint64_t rev = perft(b, 2, Rule::Reversi);
                const bool          ok  = (oth > 0 && rev == 0);
                all_ok                  = all_ok && ok;
                out_ << "rule at stuck position: Othello perft(2)=" << oth << " Reversi perft(2)=" << rev
                     << (ok ? "  ok\n" : "  MISMATCH\n");
                rule_tested = true;
                break;
              }
              b = b.passed();
              if (!b.has_moves())
                break;
              continue;
            }
            unsigned k = static_cast<unsigned>(rnd() % static_cast<unsigned>(popcount(m)));
            while (k-- > 0)
              m &= m - 1;
            b = b.play(lsb(m));
          }
        }
        if (!rule_tested)
          out_ << "rule check: no stuck position sampled (skipped)\n";

        out_ << (all_ok ? "ALL TESTS PASSED\n" : "TESTS FAILED\n");
      }
    };

  } // namespace

  int uci_loop() {
    Engine().run();
    return 0;
  }

} // namespace islay
