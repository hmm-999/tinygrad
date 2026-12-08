#include <cmath>
#include <chrono>
#include <fstream>
#include <limits>
#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
#include "models/qwen3_5vl/flm/aie2p/qwen3_5vl_npu.hpp"

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point t) { return std::chrono::duration<double>(Clock::now()-t).count(); }

static json check_scores(const buffer<bf16>& scores, const std::string& dump) {
  constexpr int vocab = 248320;
  if (scores.size() < vocab) throw std::runtime_error("short vocabulary result: " + std::to_string(scores.size()));
  std::vector<float> cpu(vocab);
  int best = -1, runner = -1;
  for (int i=0; i<vocab; ++i) {
    float s = cpu[i] = static_cast<float>(scores[i]);
    if (!std::isfinite(s)) throw std::runtime_error("non-finite logit at " + std::to_string(i));
    if (best<0 || s>cpu[best]) { runner = best; best = i; }
    else if (runner<0 || s>cpu[runner]) runner = i;
  }
  if (!dump.empty()) {
    std::ofstream f(dump, std::ios::binary);
    f.write(reinterpret_cast<const char*>(cpu.data()), cpu.size()*sizeof(float));
    if (!f) throw std::runtime_error("failed to save logits");
  }
  return {{"id",best},{"runner_up",runner},{"top",cpu[best]},{"second",cpu[runner]},{"buffer_rows",scores.size()}};
}

int main(int argc, char** argv) try {
  // Argument-free check only exercises dynamic linking.
  if (argc==1) { std::cout<<"FLM raw prompt harness linked.\n"; return 0; }
  if (argc!=7) throw std::runtime_error("MODEL ASSET_ROOT OUTPUT_DIR CONTEXT NEW_TOKENS TRIALS");
  const int ctx = std::stoi(argv[4]), n = std::stoi(argv[5]), trials = std::stoi(argv[6]);
  const std::vector<int> prompt = {760,6511,314,9338,369};
  if (n<1 || trials<1 || static_cast<int>(prompt.size())+n-1>ctx) throw std::invalid_argument("budget exceeds context");
  auto begin = Clock::now();
  LM_Config cfg;
  cfg.from_pretrained(argv[1], argv[2]);
  hrx::device dev(0);
  npu_xclbin_manager manager(npu_device::device_npu2,&dev,false);
  Q4NX weights(argv[1]);
  qwen3_5vl_npu engine(cfg, &manager, ctx);
  engine.load_weights(weights);
  const std::string out=argv[3];
  json report={{"requested_context",ctx},{"allocated_context_by_source",std::max(4096,static_cast<int>(std::bit_ceil(static_cast<unsigned>(ctx))))},
               {"prompt_ids",prompt},{"load_s",elapsed(begin)},{"runs",json::array()}};
  for (int r=0;r<trials;++r) {
    engine.clear_context();
    if (engine.get_current_context_length()!=0) throw std::runtime_error("context not empty after reset");
    std::vector<int> ids=prompt;
    json run={{"positions",json::array()},{"context_before",engine.get_current_context_length()}};
    int token=-1;
    for (int pos=0;pos<n;++pos) {
      auto t=Clock::now();
      buffer<bf16> scores = pos==0 ? engine.prefill(ids,nullptr) : engine.forward(token);
      double kernel_time = elapsed(t);
      // Dump only outside measured warm runs.
      auto cpu_start=Clock::now();
      json result=check_scores(scores, r==0 ? out+"/flm-logits-"+std::to_string(pos)+".f32" : "");
      result["model_s"]=kernel_time;
      result["argmax_and_readback_s"]=elapsed(cpu_start);
      result["context_after"]=engine.get_current_context_length();
      if (engine.get_current_context_length()!=static_cast<int>(prompt.size())+pos) throw std::runtime_error("unexpected context advancement");
      token=result["id"].get<int>();
      run["positions"].push_back(result);
      if (token==248044 || token==248046) break;
    }
    if (ids!=prompt) throw std::runtime_error("engine changed prompt IDs");
    report["runs"].push_back(run);
    std::ofstream f(out+"/raw-flm.json");
    f << report.dump(2) << '\n';
    std::cout << "RAW_FLMLM_RUN " << r << " " << run.dump() << "\n" << std::flush;
  }
  return 0;
} catch(const std::exception& e) { std::cerr << "raw FLM benchmark: " << e.what() << "\n"; return 2; }

// The executable normally provides its own asset search. This harness passes the installed root explicitly.
namespace utils { std::string find_xclbin_path() { throw std::logic_error("explicit FLM asset root required"); } }
