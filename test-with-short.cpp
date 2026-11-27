#include <iostream>
#include <string>
#include <vector>
#include <chrono>
#include <cstdio>
#include <fstream> 

// pull in the public whisper API
#include "whisper.h"

// ---------------------------------------------------------------------------
// Read a 16 kHz mono WAV file into a float vector (-1..1).
// ---------------------------------------------------------------------------
static bool read_wav(const std::string & fname, std::vector<float> & pcmf32) {
    FILE * f = fopen(fname.c_str(), "rb");
    if (!f) { fprintf(stderr, "failed to open '%s'\n", fname.c_str()); return false; }

    // skip 44-byte RIFF header
    char buf[64];
    if (fread(buf, 1, 44, f) != 44) { fclose(f); return false; }

    // read remaining bytes as int16 samples
    std::vector<int16_t> pcm16;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 44, SEEK_SET);
    pcm16.resize((sz - 44) / sizeof(int16_t));
    fread(pcm16.data(), sizeof(int16_t), pcm16.size(), f);
    fclose(f);

    pcmf32.resize(pcm16.size());
    for (size_t i = 0; i < pcm16.size(); ++i) {
        pcmf32[i] = pcm16[i] / 32768.0f;
    }
    return true;
}

int main() {
    const std::string model_path = "ggml-km-q4_0.bin";
    // const std::string model_path = "ggml-model.bin";
    const std::string audio_path = "audio/bn-en.wav";
    const std::string output_path = "khmer_result.txt";

    // 1) load model
    whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu = false;
    cparams.flash_attn = true;

    auto t_load0 = std::chrono::high_resolution_clock::now();
    whisper_context * ctx = whisper_init_from_file_with_params(model_path.c_str(), cparams);
    auto t_load1 = std::chrono::high_resolution_clock::now();
    if (!ctx) { std::cerr << "failed to load model\n"; return 1; }

    // 2) read audio
    std::vector<float> pcmf32;
    if (!read_wav(audio_path, pcmf32)) { whisper_free(ctx); return 1; }
    std::cout << "audio samples: " << pcmf32.size()
              << " (" << (pcmf32.size() / 16000.0) << " s)\n";

    // 3) set params
    whisper_full_params params = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    params.print_realtime   = false;
    params.print_progress   = false;
    params.print_timestamps = false;
    params.print_special    = false;
    params.translate        = false;
    params.language         = "en";
    params.n_threads        = 4;
    params.offset_ms        = 0;
    params.no_context       = true;
    params.single_segment   = true;
    params.no_timestamps    = true;
    params.temperature      = 0.0f;
    params.temperature_inc  = -1.0f;
    params.greedy.best_of   = 1;
    params.beam_search.beam_size = 1;

    // ADD THIS LINE:
    params.audio_ctx        = 400;           // -ac 400 (This cuts the encode time in half!)

    // 4) run
    auto t0 = std::chrono::high_resolution_clock::now();
    int rc = whisper_full(ctx, params, pcmf32.data(), (int)pcmf32.size());
    auto t1 = std::chrono::high_resolution_clock::now();

    if (rc != 0) { std::cerr << "whisper_full failed rc=" << rc << "\n"; whisper_free(ctx); return 1; }

    // 5) print & save result
    int n = whisper_full_n_segments(ctx);
    std::string text;
    for (int i = 0; i < n; ++i) text += whisper_full_get_segment_text(ctx, i);

    std::cout << "--- result ---\n" << text << "\n--------------\n";

    // <-- ADDED file writing block -->
    std::ofstream outfile(output_path);
    if (outfile.is_open()) {
        outfile << text;
        outfile.close();
        std::cout << "Result saved to " << output_path << "\n";
    } else {
        std::cerr << "Failed to open " << output_path << " for writing.\n";
    }

    // 6) timings
    auto ms = [](auto a, auto b){ return std::chrono::duration<double, std::milli>(b - a).count(); };
    std::cout << "load  : " << ms(t_load0, t_load1) << " ms\n";
    std::cout << "total : " << ms(t0, t1) << " ms\n";

    whisper_free(ctx);
    return 0;
}