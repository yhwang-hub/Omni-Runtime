#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "Omni-Runtime/inference/common/logits_eval/logits_eval_runner.h"
#include "Omni-Runtime/inference/engine/inference_engine.h"
#include "Omni-Runtime/utils/utils.h"

namespace {

struct CliOptions final {
  std::string config_path;
  std::string json_out_path;
  omni_runtime::inference::LogitsCorpusEvalConfig eval_config;
};

void PrintUsage(const char *const program) {
  std::cout
      << "Usage: " << program << " --config <model.conf> [options]\n\n"
      << "Options:\n"
      << "  --config <path>            Path to model .conf file (required)\n"
      << "  --text-file <path>         Input UTF-8 text corpus (required unless --kld-ref is set)\n"
      << "  --context-size <N>         Window length in tokens (default: 512)\n"
      << "  --stride <S>               Window stride in tokens (default: 256)\n"
      << "  --max-windows <K>          Maximum windows to evaluate (0 = all, default: 0)\n"
      << "  --bucket-size <B>          Position bucket size in tokens for long-context PPL (0 = off)\n"
      << "  --full-first-window        Score all positions in window 0 (default: skip prefix)\n"
      << "  --dump-logits <path>       Stream FP16 logits + token IDs to a binary reference file\n"
      << "  --kld-ref <path>           Compare against a reference logits file (KLD/Top-1/Top-5)\n"
      << "  --json-out <path>          Write structured JSON summary report\n"
      << "  -h, --help                 Show this help message\n";
}

bool ParseArgs(const std::vector<std::string> &args, CliOptions *const opts) {
  OMNI_RETURN_VAL_IF(opts == nullptr || args.empty(), false);
  for (size_t i = 1U; i < args.size(); ++i) {
    const std::string &arg = args[i];
    auto next_val = [&](std::string *const out) -> bool {
      OMNI_RETURN_VAL_IF(out == nullptr || i + 1U >= args.size(), false);
      ++i;
      *out = args[i];
      return true;
    };
    if (arg == "-h" || arg == "--help") {
      PrintUsage(args[0].c_str());
      std::exit(0);
    } else if (arg == "--config") {
      OMNI_RETURN_VAL_IF(!next_val(&opts->config_path), false);
    } else if (arg == "--text-file") {
      OMNI_RETURN_VAL_IF(!next_val(&opts->eval_config.text_file), false);
    } else if (arg == "--dump-logits") {
      OMNI_RETURN_VAL_IF(!next_val(&opts->eval_config.dump_logits_path), false);
    } else if (arg == "--kld-ref") {
      OMNI_RETURN_VAL_IF(!next_val(&opts->eval_config.kld_ref_path), false);
    } else if (arg == "--json-out") {
      OMNI_RETURN_VAL_IF(!next_val(&opts->json_out_path), false);
    } else if (arg == "--context-size") {
      std::string val;
      OMNI_RETURN_VAL_IF(!next_val(&val), false);
      opts->eval_config.context_size_tokens = std::stoi(val);
    } else if (arg == "--stride") {
      std::string val;
      OMNI_RETURN_VAL_IF(!next_val(&val), false);
      opts->eval_config.stride_tokens = std::stoi(val);
    } else if (arg == "--max-windows") {
      std::string val;
      OMNI_RETURN_VAL_IF(!next_val(&val), false);
      opts->eval_config.max_windows = std::stoi(val);
    } else if (arg == "--bucket-size") {
      std::string val;
      OMNI_RETURN_VAL_IF(!next_val(&val), false);
      opts->eval_config.bucket_size_tokens = std::stoi(val);
    } else if (arg == "--full-first-window") {
      opts->eval_config.is_full_first_window = true;
    } else {
      std::cerr << "Unknown option: " << arg << "\n";
      return false;
    }
  }
  OMNI_RETURN_VAL_IF(opts->config_path.empty(), false);
  OMNI_RETURN_VAL_IF(opts->eval_config.text_file.empty() && opts->eval_config.kld_ref_path.empty(),
                     false);
  return true;
}

std::string EscapeJson(const std::string &text) {
  std::string out;
  out.reserve(text.size() + 8U);
  for (const char ch : text) {
    if (ch == '\"') {
      out += "\\\"";
    } else if (ch == '\\') {
      out += "\\\\";
    } else if (ch == '\n') {
      out += "\\n";
    } else if (ch == '\r') {
      out += "\\r";
    } else if (ch == '\t') {
      out += "\\t";
    } else {
      out.push_back(ch);
    }
  }
  return out;
}

bool WriteJsonReport(const CliOptions &opts,
                     const omni_runtime::inference::LogitsCorpusEvalSummary &summary) {
  std::ofstream jout(opts.json_out_path, std::ios::trunc);
  OMNI_RETURN_VAL_IF(!jout.good(), false);
  jout << std::fixed << std::setprecision(6) << "{\n"
       << "  \"config\": \"" << EscapeJson(opts.config_path) << "\",\n"
       << "  \"text_file\": \"" << EscapeJson(opts.eval_config.text_file) << "\",\n"
       << "  \"context_size\": " << summary.context_size_tokens << ",\n"
       << "  \"stride\": " << summary.stride_tokens << ",\n"
       << "  \"windows\": " << summary.window_count << ",\n"
       << "  \"scored_tokens\": " << summary.scored_token_count << ",\n"
       << "  \"mean_nll\": " << summary.mean_nll << ",\n"
       << "  \"nll_se\": " << summary.nll_se << ",\n"
       << "  \"perplexity\": " << summary.perplexity << ",\n"
       << "  \"perplexity_se\": " << summary.perplexity_se << ",\n"
       << "  \"top1_accuracy\": " << summary.top1_accuracy << ",\n"
       << "  \"eval_time_ms\": " << summary.eval_time_ms << ",\n"
       << "  \"scored_tok_per_sec\": " << summary.scored_tok_per_sec << ",\n"
       << "  \"position_buckets\": [";
  for (size_t i = 0U; i < summary.position_buckets.size(); ++i) {
    const auto &b = summary.position_buckets[i];
    if (i > 0U) {
      jout << ", ";
    }
    jout << "{\"start\": " << b.start_position << ", \"end\": " << b.end_position
         << ", \"scored_tokens\": " << b.scored_token_count
         << ", \"perplexity\": " << b.perplexity()
         << ", \"top1_accuracy\": " << b.top1_accuracy() << "}";
  }
  jout << "]";
  if (summary.has_kld) {
    jout << ",\n"
         << "  \"kld_ref\": \"" << EscapeJson(opts.eval_config.kld_ref_path) << "\",\n"
         << "  \"ref_perplexity\": " << summary.ref_perplexity << ",\n"
         << "  \"delta_ppl_pct\": " << summary.delta_ppl_pct << ",\n"
         << "  \"mean_kld\": " << summary.mean_kld_nats << ",\n"
         << "  \"kld_p50\": " << summary.kld_p50_nats << ",\n"
         << "  \"kld_p95\": " << summary.kld_p95_nats << ",\n"
         << "  \"kld_p99\": " << summary.kld_p99_nats << ",\n"
         << "  \"top1_agreement\": " << summary.top1_agreement << ",\n"
         << "  \"top5_agreement\": " << summary.top5_agreement << ",\n"
         << "  \"max_abs_logit_diff\": " << summary.max_abs_logit_diff << "\n";
  } else {
    jout << "\n";
  }
  jout << "}\n";
  return jout.good();
}

} // namespace

int main(int argc, char *argv[]) {
  std::vector<std::string> args;
  args.reserve(static_cast<size_t>(argc));
  for (int i = 0; i < argc; ++i) {
    args.emplace_back(argv[i]);
  }
  CliOptions opts;
  if (!ParseArgs(args, &opts)) {
    PrintUsage(argv[0]);
    return 1;
  }

  omni_runtime::inference::InferenceEngine engine;
  std::cout << "[omni-ppl] Initializing model from: " << opts.config_path << std::endl;
  if (!engine.Init(opts.config_path)) {
    std::cerr << "[omni-ppl] Engine Init failed: " << engine.error_message() << "\n";
    return 1;
  }

  omni_runtime::inference::LogitsCorpusEvalSummary summary;
  std::string eval_error;
  const auto progress_cb = [](const omni_runtime::inference::LogitsWindowProgress &prog) {
    std::cout << std::fixed << std::setprecision(4) << "  [Window " << prog.window_index << "/"
              << prog.total_windows << "] scored=" << prog.scored_token_count
              << " win_ppl=" << prog.window_perplexity << " running_ppl=" << prog.running_perplexity
              << " top1=" << std::setprecision(2) << (prog.window_top1_accuracy * 100.0) << "%"
              << " time=" << std::setprecision(1) << prog.eval_time_ms << " ms";
    if (prog.has_kld) {
      std::cout << " running_kld=" << std::setprecision(5) << prog.running_kld_nats
                << " top1_agree=" << std::setprecision(2) << (prog.running_top1_agreement * 100.0)
                << "%";
    }
    std::cout << std::endl;
  };
  const auto never_cancel = []() { return false; };
  if (!omni_runtime::inference::LogitsEvalRunner::Run(&engine, opts.eval_config, progress_cb,
                                                      never_cancel, &summary, &eval_error)) {
    std::cerr << "[omni-ppl] Evaluation failed: " << eval_error << "\n";
    return 1;
  }

  std::cout << "\n================ Omni-Runtime PPL / KLD Summary ================\n"
            << std::fixed << std::setprecision(4)
            << "  Config:          " << opts.config_path << "\n"
            << "  Windows:         " << summary.window_count
            << " (context=" << summary.context_size_tokens
            << ", stride=" << summary.stride_tokens << ")\n"
            << "  Scored Tokens:   " << summary.scored_token_count << "\n"
            << "  Mean NLL:        " << summary.mean_nll << " +/- " << summary.nll_se << "\n"
            << "  Perplexity:      " << summary.perplexity << " +/- " << summary.perplexity_se
            << "\n"
            << "  Next-Token Top1: " << std::setprecision(2) << (summary.top1_accuracy * 100.0)
            << "% (" << summary.top1_hit_count << "/" << summary.scored_token_count << ")\n"
            << "  Throughput:      " << std::setprecision(1) << summary.scored_tok_per_sec
            << " scored tok/s (" << summary.eval_time_ms << " ms)\n";
  if (summary.has_kld) {
    std::cout << "  --- KLD Comparison vs Reference (" << opts.eval_config.kld_ref_path << ") ---\n"
              << std::fixed << std::setprecision(5)
              << "  Mean KLD:        " << summary.mean_kld_nats << " nats (p50="
              << summary.kld_p50_nats << ", p95=" << summary.kld_p95_nats
              << ", p99=" << summary.kld_p99_nats << ")\n"
              << std::setprecision(4) << "  Ref PPL:         " << summary.ref_perplexity
              << " -> Cand PPL: " << summary.perplexity << " ("
              << (summary.delta_ppl_pct >= 0.0 ? "+" : "") << std::setprecision(2)
              << summary.delta_ppl_pct << "%)\n"
              << "  Top-1 Agree:     " << (summary.top1_agreement * 100.0) << "% ("
              << summary.top1_match_count << "/" << summary.kld_row_count << ")\n"
              << "  Top-5 Agree:     " << (summary.top5_agreement * 100.0) << "% ("
              << summary.top5_match_count << "/" << summary.kld_row_count << ")\n"
              << "  Max Logit Diff:  " << std::setprecision(4) << summary.max_abs_logit_diff
              << "\n";
  }
  std::cout << "================================================================\n";

  if (!opts.json_out_path.empty()) {
    if (!WriteJsonReport(opts, summary)) {
      std::cerr << "[omni-ppl] Failed to write JSON report: " << opts.json_out_path << "\n";
      return 1;
    }
    std::cout << "[omni-ppl] Wrote JSON report to: " << opts.json_out_path << "\n";
  }
  return 0;
}
