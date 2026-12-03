#ifndef ISLAY_PERFT_HPP
#define ISLAY_PERFT_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

#include "board.hpp"
#include "common.hpp"
#include "options.hpp"

namespace islay {

  [[nodiscard]] std::uint64_t perft(const Board &b, int depth, Rule rule) noexcept;

  class PerftTT {
  public:
    explicit PerftTT(std::size_t mib = 512) { resize(mib); }

    void resize(std::size_t mib);

    void clear() noexcept;

    [[nodiscard]] std::size_t slots() const noexcept { return mask_ + 1; }

    [[nodiscard]] bool probe(const Board &key, int depth, std::uint64_t &nodes) const noexcept;
    void               store(const Board &key, int depth, std::uint64_t nodes) noexcept;

  private:
    struct Entry {
      Board         board;
      std::uint64_t nodes;
      std::int32_t  depth;
    };
    std::vector<Entry> table_;
    std::size_t        mask_ = 0;
  };

  [[nodiscard]] std::uint64_t perft_cached(const Board &b, int depth, PerftTT &tt, Rule rule) noexcept;

} // namespace islay

#endif
