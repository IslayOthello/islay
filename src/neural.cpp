#include "neural.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "nn.hpp"

#if defined(ISLAY_ONNX_ENABLED)
#include <onnxruntime_cxx_api.h>
#endif

namespace islay {

  void encode_neural_board(const Board &board, std::span<float, kNeuralInputSize> planes) {
    if (board.player & board.opponent)
      throw std::invalid_argument("neural input has overlapping discs");
    for (int sq = 0; sq < 64; ++sq) {
      planes[sq]      = static_cast<float>((board.player >> sq) & 1);
      planes[64 + sq] = static_cast<float>((board.opponent >> sq) & 1);
    }
  }

  void encode_neural_board_v3(const Board &board, std::span<float, kNeuralInputSizeV3> planes) {
    if (board.player & board.opponent)
      throw std::invalid_argument("neural input has overlapping discs");
    constexpr Bitboard kNotA     = 0xFEFEFEFEFEFEFEFEULL;
    constexpr Bitboard kNotH     = 0x7F7F7F7F7F7F7F7FULL;
    const Bitboard     occ       = board.player | board.opponent;
    const Bitboard     empty     = ~occ;
    const Bitboard     leg_p     = board.moves();
    const Bitboard     leg_o     = Board{board.opponent, board.player}.moves();
    const Bitboard     adj_empty = ((empty << 1) & kNotA) | ((empty >> 1) & kNotH) | (empty << 8) | (empty >> 8) |
                                   ((empty << 9) & kNotA) | ((empty >> 7) & kNotA) | ((empty << 7) & kNotH) |
                                   ((empty >> 9) & kNotH);
    const Bitboard     frontier  = occ & adj_empty;
    const float        parity    = ((64 - popcount(occ)) & 1) ? 1.0f : 0.0f;
    for (int sq = 0; sq < 64; ++sq) {
      planes[sq]       = static_cast<float>((board.player >> sq) & 1);
      planes[64 + sq]  = static_cast<float>((board.opponent >> sq) & 1);
      planes[128 + sq] = static_cast<float>((leg_p >> sq) & 1);
      planes[192 + sq] = static_cast<float>((leg_o >> sq) & 1);
      planes[256 + sq] = static_cast<float>((frontier >> sq) & 1);
      planes[320 + sq] = parity;
    }
  }

  bool neural_selftest() {
    std::array<float, kNeuralInputSize> input{};
    for (int side = 0; side < 2; ++side) {
      for (int sq = 0; sq < 64; ++sq) {
        const Board board = side ? Board{0, square_bb(sq)} : Board{square_bb(sq), 0};
        for (int symmetry = 0; symmetry < 8; ++symmetry) {
          encode_neural_board(board.symmetry(symmetry), input);
          for (int i = 0; i < kNeuralInputSize; ++i) {
            if (input[i] != (i == side * 64 + symmetry_action(sq, symmetry) ? 1.0f : 0.0f))
              return false;
          }
        }
      }
    }
    std::array<float, kNeuralInputSizeV3> v3{};
    const Board                           start = Board::start();
    encode_neural_board_v3(start, v3);
    if (v3[128 + 19] != 1.0f || v3[192 + 20] != 1.0f || v3[256 + 27] != 1.0f || v3[320] != 0.0f)
      return false;
    const Board after = start.play(19);
    encode_neural_board_v3(after, v3);
    if (v3[320] != 1.0f)
      return false;
    for (int sym = 1; sym < 8; ++sym) {
      std::array<float, kNeuralInputSizeV3> vs{};
      encode_neural_board_v3(after.symmetry(sym), vs);
      for (int sq = 0; sq < 64; ++sq) {
        const int ssq = symmetry_action(sq, sym);
        for (int p = 0; p < 6; ++p) {
          if (vs[p * 64 + ssq] != v3[p * 64 + sq])
            return false;
        }
      }
    }
    try {
      encode_neural_board(Board{1, 1}, input);
    } catch (const std::invalid_argument &) {
      return true;
    }
    return false;
  }

#if defined(ISLAY_ONNX_ENABLED)
  struct NeuralEvaluator::Impl {
    Ort::Env        env{ORT_LOGGING_LEVEL_ERROR, "islay"};
    Ort::Session    session{nullptr};
    Ort::MemoryInfo memory             = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    int             input_planes       = 2;
    int             model_input_planes = 2;
    int             coreml_chunk       = 12;

    Impl(const std::string &path, bool optimize, bool allow_coreml, int static_coreml_batch) {
      std::ifstream file(path, std::ios::binary | std::ios::ate);
      if (!file)
        throw std::runtime_error("cannot open EvalFile");
      const auto bytes = file.tellg();
      if (bytes <= 0 || bytes > 64 * 1024 * 1024)
        throw std::runtime_error("EvalFile must be a single ONNX file of at most 64 MiB");
      std::vector<char> data(static_cast<std::size_t>(bytes));
      file.seekg(0);
      if (!file.read(data.data(), static_cast<std::streamsize>(data.size())))
        throw std::runtime_error("cannot read EvalFile");
      Ort::SessionOptions options;
      options.SetIntraOpNumThreads(1);
      options.SetInterOpNumThreads(1);
      options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
      options.SetGraphOptimizationLevel(optimize ? ORT_ENABLE_ALL : ORT_DISABLE_ALL);
      options.AddConfigEntry("session.intra_op.allow_spinning", "0");
      options.AddConfigEntry("session.inter_op.allow_spinning", "0");
      int batch_dim = -1;
#if defined(ISLAY_COREML_ENABLED)
      if (allow_coreml) {
        const auto providers = Ort::GetAvailableProviders();
        if (std::find(providers.begin(), providers.end(), "CoreMLExecutionProvider") != providers.end()) {
          if (static_coreml_batch > 0) {
            options.AddFreeDimensionOverrideByName("batch", static_coreml_batch);
            options.AppendExecutionProvider("CoreML", {{"MLComputeUnits", "ALL"}, {"RequireStaticInputShapes", "1"}});
            coreml_chunk = static_coreml_batch;
            batch_dim    = static_coreml_batch;
          } else {
            options.AppendExecutionProvider("CoreML", {{"MLComputeUnits", "ALL"}});
          }
          backend = "onnx-coreml";
        }
      }
#else
      (void) allow_coreml;
      (void) static_coreml_batch;
#endif
      session = Ort::Session(env, data.data(), data.size(), options);
      if (session.GetInputCount() != 1 || session.GetOutputCount() != 3)
        throw std::runtime_error("expected one input and three outputs");
      Ort::AllocatorWithDefaultOptions allocator;
      if (std::string(session.GetInputNameAllocated(0, allocator).get()) != "board" ||
          std::string(session.GetOutputNameAllocated(0, allocator).get()) != "policy_logits" ||
          std::string(session.GetOutputNameAllocated(1, allocator).get()) != "wdl" ||
          std::string(session.GetOutputNameAllocated(2, allocator).get()) != "margin")
        throw std::runtime_error("unexpected neural input/output names");
      const auto check = [](const Ort::TypeInfo &type, const std::vector<std::int64_t> &shape) {
        const auto tensor = type.GetTensorTypeAndShapeInfo();
        if (tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || tensor.GetShape() != shape)
          throw std::runtime_error("unexpected neural input/output shape or dtype");
      };
      const auto in_type   = session.GetInputTypeInfo(0);
      const auto in_tensor = in_type.GetTensorTypeAndShapeInfo();
      const auto in_shape  = in_tensor.GetShape();
      if (in_tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
          (in_shape != std::vector<std::int64_t>{batch_dim, 2, 8, 8} &&
           in_shape != std::vector<std::int64_t>{batch_dim, 6, 8, 8}))
        throw std::runtime_error("unexpected neural input/output shape or dtype");
      model_input_planes = static_cast<int>(in_shape[1]);
      check(session.GetOutputTypeInfo(0), {batch_dim, 65});
      check(session.GetOutputTypeInfo(1), {batch_dim, 1});
      check(session.GetOutputTypeInfo(2), {batch_dim, 1});
    }

    std::string metadata(const char *key) {
      Ort::AllocatorWithDefaultOptions allocator;
      const auto value = session.GetModelMetadata().LookupCustomMetadataMapAllocated(key, allocator);
      if (!value)
        throw std::runtime_error(std::string("missing neural metadata: ") + key);
      return value.get();
    }

    const char *backend = "onnx-cpu";
  };

  const char *neural_backend() noexcept {
#if defined(ISLAY_COREML_ENABLED)
    try {
      const auto providers = Ort::GetAvailableProviders();
      if (std::find(providers.begin(), providers.end(), "CoreMLExecutionProvider") != providers.end())
        return "onnx-coreml";
    } catch (...) {
    }
#endif
    return "onnx-cpu";
  }
  const char *neural_runtime_version() noexcept { return OrtGetApiBase()->GetVersionString(); }

  NeuralEvaluator::NeuralEvaluator(const std::string &path, bool optimize, bool allow_coreml, int static_coreml_batch) :
      impl_(std::make_unique<Impl>(path, optimize, allow_coreml, static_coreml_batch)) {
    const auto arch = impl_->metadata("islay.arch");
    const auto enc  = impl_->metadata("islay.encoding");
    if (arch == "b8c64-v2" && enc == "relative-2x8x8-a1-v1") {
      impl_->input_planes = 2;
    } else if (arch == "b10c128-se-v3" && enc == "relative-6x8x8-a1-v1") {
      impl_->input_planes = 6;
    } else {
      throw std::runtime_error("unsupported neural architecture or encoding");
    }
    if (impl_->model_input_planes != impl_->input_planes)
      throw std::runtime_error("unexpected neural input/output shape or dtype");
    if (impl_->metadata("islay.policy") != "a1-h8-pass65-v1" ||
        impl_->metadata("islay.value") != "relative-wdl-margin-v2")
      throw std::runtime_error("unsupported neural architecture or encoding");
    const auto identity = impl_->metadata("islay.checkpoint_sha256");
    const auto steps    = impl_->metadata("islay.training_steps");
    if (identity.size() != 64 || identity.find_first_not_of("0123456789abcdef") != std::string::npos || steps.empty() ||
        steps.size() > 20 || steps.find_first_not_of("0123456789") != std::string::npos)
      throw std::runtime_error("invalid neural checkpoint identity/training steps");
    description_ = std::string(impl_->backend) + " " + arch + " checkpoint " + identity + " training_steps " + steps;
    if (steps.find_first_not_of('0') == std::string::npos)
      description_ += " (untrained initialization)";
    const Board board = Board::start();
    Evaluation  output;
    evaluate(std::span(&board, 1), std::span(&output, 1), {});
  }

  NeuralEvaluator::~NeuralEvaluator() = default;

  void NeuralEvaluator::evaluate(std::span<const Board> boards, std::span<Evaluation> outputs, std::stop_token stop) {
    if (boards.size() != outputs.size() || boards.size() > kNeuralMaxBatch)
      throw std::invalid_argument("neural batch must have matching spans and at most 128 boards");
    if (boards.empty() || stop.stop_requested())
      return;
    const std::size_t               n            = boards.size();
    const bool                      is_coreml    = (impl_->backend == std::string_view("onnx-coreml"));
    const auto                      coreml_chunk = static_cast<std::size_t>(impl_->coreml_chunk);
    const int                       planes       = impl_->input_planes;
    const std::size_t               stride       = static_cast<std::size_t>(planes) * 64;
    thread_local std::vector<float> input;

    for (std::size_t offset = 0; offset < n;) {
      if (stop.stop_requested())
        return;
      const std::size_t chunk_n    = is_coreml ? std::min(coreml_chunk, n - offset) : n;
      const std::size_t eval_batch = is_coreml ? coreml_chunk : n;

      input.assign(eval_batch * stride, 0.0f);
      for (std::size_t i = 0; i < chunk_n; ++i) {
        if (planes == 6)
          encode_neural_board_v3(boards[offset + i],
                                 std::span<float, kNeuralInputSizeV3>(input.data() + i * stride, kNeuralInputSizeV3));
        else
          encode_neural_board(boards[offset + i],
                              std::span<float, kNeuralInputSize>(input.data() + i * stride, kNeuralInputSize));
      }
      const std::array<std::int64_t, 4> shape{static_cast<std::int64_t>(eval_batch), planes, 8, 8};
      auto input_tensor = Ort::Value::CreateTensor<float>(impl_->memory, input.data(), input.size(), shape.data(), 4);
      const char              *input_names[]  = {"board"};
      const char              *output_names[] = {"policy_logits", "wdl", "margin"};
      Ort::RunOptions          run;
      const std::stop_callback cancel(stop, [&run]() noexcept {
        auto *status = Ort::GetApi().RunOptionsSetTerminate(run);
        if (status)
          Ort::GetApi().ReleaseStatus(status);
      });
      try {
        auto result = impl_->session.Run(run, input_names, &input_tensor, 1, output_names, 3);
        if (stop.stop_requested())
          return;
        if (result[0].GetTensorTypeAndShapeInfo().GetShape() !=
                    std::vector<std::int64_t>{static_cast<std::int64_t>(eval_batch), 65} ||
            result[1].GetTensorTypeAndShapeInfo().GetShape() !=
                    std::vector<std::int64_t>{static_cast<std::int64_t>(eval_batch), 1} ||
            result[2].GetTensorTypeAndShapeInfo().GetShape() !=
                    std::vector<std::int64_t>{static_cast<std::int64_t>(eval_batch), 1})
          throw std::runtime_error("neural runtime output shape mismatch");
        const auto *policy = result[0].GetTensorData<float>();
        const auto *wdl    = result[1].GetTensorData<float>();
        const auto *margin = result[2].GetTensorData<float>();
        for (std::size_t i = 0; i < chunk_n; ++i) {
          if (!std::isfinite(wdl[i]) || std::abs(wdl[i]) > 1 || !std::isfinite(margin[i]) || std::abs(margin[i]) > 1 ||
              !std::all_of(policy + i * 65, policy + (i + 1) * 65, [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("neural runtime returned non-finite logits or invalid value");
        }
        for (std::size_t i = 0; i < chunk_n; ++i) {
          std::copy_n(policy + i * 65, 65, outputs[offset + i].logits.begin());
          outputs[offset + i].value  = wdl[i];
          outputs[offset + i].margin = margin[i];
        }
      } catch (const Ort::Exception &) {
        if (!stop.stop_requested())
          throw;
        return;
      }
      offset += chunk_n;
    }
  }
#else
  struct NeuralEvaluator::Impl {
    std::unique_ptr<NativeNeuralNet> net;
    explicit Impl(const std::string &path) {
      if (!path.empty() && path != "<empty>")
        throw std::runtime_error("ONNX EvalFile requires an ONNX-enabled build; configure with -DISLAY_ONNX=ON");
      net = std::make_unique<NativeNeuralNet>();
    }
  };

  const char *neural_backend() noexcept {
#if defined(__ARM_NEON)
    return "native-neon";
#else
    return "native-simd";
#endif
  }
  const char *neural_runtime_version() noexcept { return "1.0.0-cpp"; }

  NeuralEvaluator::NeuralEvaluator(const std::string &path, bool, bool, int) : impl_(std::make_unique<Impl>(path)) {
    description_ = std::string(neural_backend()) + " b8c64-v2";
    if (!path.empty() && path != "<empty>")
      description_ += " file " + path;
    else
      description_ += " (random initialization)";
  }

  NeuralEvaluator::~NeuralEvaluator() = default;

  void NeuralEvaluator::evaluate(std::span<const Board> boards, std::span<Evaluation> outputs, std::stop_token stop) {
    if (boards.size() != outputs.size())
      throw std::invalid_argument("neural batch must have matching spans");
    if (boards.empty() || stop.stop_requested())
      return;
    impl_->net->evaluate_batch(boards, outputs, true);
  }
#endif
} // namespace islay
