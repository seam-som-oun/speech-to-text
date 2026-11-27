#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

#include "whisper.h"

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------
static const int   SR               = 16000;
static const float MAX_CHUNK_S      = 10.0f;  // Khmer needs MANY tokens per second; keep chunks short
static const float SEARCH_BACK_S    = 3.0f;   // look for a quiet spot in the last 3 s of a chunk
static const int   N_THREADS        = 4;
static const bool  USE_BEAM_SEARCH  = false;
static const int   BEAM_SIZE        = 5;
static const bool  TEMP_FALLBACK    = false;  // true = retry bad decodes (slower)
static const bool  SHRINK_AUDIO_CTX = false;  // true = faster encode, may hurt accuracy
static const bool  STRIP_LEADING_ASCII = true; // removes stray English word like "and" at the start

// ---------------------------------------------------------------------------
// WAV reader (walks RIFF chunks; 16 kHz 16-bit PCM, mono or stereo)
// ---------------------------------------------------------------------------
static bool read_wav(const std::string & fname, std::vector<float> & pcmf32) {
    std::ifstream f(fname, std::ios::binary);
    if (!f) { fprintf(stderr, "failed to open '%s'\n", fname.c_str()); return false; }

    char riff[4], wave[4];
    uint32_t riff_size = 0;
    f.read(riff, 4); f.read((char *)&riff_size, 4); f.read(wave, 4);
    if (!f || memcmp(riff, "RIFF", 4) || memcmp(wave, "WAVE", 4)) {
        fprintf(stderr, "not a RIFF/WAVE file\n");
        return false;
    }

    uint16_t fmt = 0, channels = 0, bits = 0;
    uint32_t rate = 0;
    bool have_fmt = false;

    while (f) {
        char id[4];
        uint32_t size = 0;
        if (!f.read(id, 4) || !f.read((char *)&size, 4)) break;

        if (!memcmp(id, "fmt ", 4)) {
            uint32_t byte_rate = 0;
            uint16_t align = 0;
            f.read((char *)&fmt, 2);
            f.read((char *)&channels, 2);
            f.read((char *)&rate, 4);
            f.read((char *)&byte_rate, 4);
            f.read((char *)&align, 2);
            f.read((char *)&bits, 2);
            if (size > 16) f.seekg(size - 16, std::ios::cur);
            have_fmt = true;
        } else if (!memcmp(id, "data", 4)) {
            if (!have_fmt || fmt != 1 || bits != 16 || rate != 16000 ||
                (channels != 1 && channels != 2)) {
                fprintf(stderr,
                        "need 16 kHz 16-bit PCM (got fmt=%u ch=%u bits=%u rate=%u)\n"
                        "convert: ffmpeg -i in.wav -ar 16000 -ac 1 -c:a pcm_s16le out.wav\n",
                        fmt, channels, bits, rate);
                return false;
            }
            if (size == 0 || size == 0xFFFFFFFFu) {
                std::streampos cur = f.tellg();
                f.seekg(0, std::ios::end);
                std::streampos end = f.tellg();
                f.seekg(cur);
                size = (uint32_t)(end - cur);
            }
            std::vector<int16_t> pcm16(size / 2);
            f.read((char *)pcm16.data(), pcm16.size() * 2);
            pcm16.resize((size_t)f.gcount() / 2);

            if (channels == 1) {
                pcmf32.resize(pcm16.size());
                for (size_t i = 0; i < pcm16.size(); ++i) pcmf32[i] = pcm16[i] / 32768.0f;
            } else {
                pcmf32.resize(pcm16.size() / 2);
                for (size_t i = 0; i < pcmf32.size(); ++i)
                    pcmf32[i] = (pcm16[2 * i] + pcm16[2 * i + 1]) / 65536.0f;
            }
            return !pcmf32.empty();
        } else {
            f.seekg(size + (size & 1), std::ios::cur);
        }
    }
    fprintf(stderr, "no data chunk found\n");
    return false;
}

// ---------------------------------------------------------------------------
// Pick a chunk end: quietest 20 ms frame in [end - SEARCH_BACK_S, end]
// ---------------------------------------------------------------------------
static size_t find_cut(const std::vector<float> & x, size_t start, size_t max_end) {
    const size_t frame = SR / 50; // 20 ms
    size_t lo = max_end - (size_t)(SEARCH_BACK_S * SR);
    if (lo < start + SR) lo = start + SR;
    size_t best = max_end;
    double best_e = 1e30;
    for (size_t p = lo; p + frame <= max_end; p += frame) {
        double e = 0;
        for (size_t i = 0; i < frame; ++i) e += (double)x[p + i] * x[p + i];
        if (e < best_e) { best_e = e; best = p + frame / 2; }
    }
    return best;
}

// ---------------------------------------------------------------------------
// UTF-8 helpers
// ---------------------------------------------------------------------------
static std::string sanitize_utf8(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        unsigned char c = (unsigned char)s[i];
        size_t len = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 0;
        bool ok = len > 0 && i + len <= s.size();
        for (size_t k = 1; ok && k < len; ++k) ok = ((unsigned char)s[i + k] & 0xC0) == 0x80;
        if (ok) { out.append(s, i, len); i += len; } else { ++i; }
    }
    return out;
}

// Remove leading spaces and a leading run of ASCII letters (e.g. " and ")
static std::string strip_leading_ascii(const std::string & s) {
    size_t i = 0;
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n')) ++i;
    size_t j = i;
    while (j < s.size() && (unsigned char)s[j] < 0x80 && s[j] != ' ') ++j;
    if (j > i && j < s.size()) { // an ASCII word followed by more text
        i = j;
        while (i < s.size() && s[i] == ' ') ++i;
    }
    return s.substr(i);
}

int main(int argc, char ** argv) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8); // fixes the "ß₧ÿß₧ô..." mojibake in the console
#endif
    const std::string model_path  = argc > 1 ? argv[1] : "ggml-km-q4_0.bin";
    const std::string audio_path  = argc > 2 ? argv[2] : "audio/sample_001.wav";
    const std::string output_path = argc > 3 ? argv[3] : "khmer_result.txt";

    whisper_context_params cparams = whisper_context_default_params();
    cparams.use_gpu    = false;
    cparams.flash_attn = true;

    auto t_load0 = std::chrono::high_resolution_clock::now();
    whisper_context * ctx = whisper_init_from_file_with_params(model_path.c_str(), cparams);
    auto t_load1 = std::chrono::high_resolution_clock::now();
    if (!ctx) { std::cerr << "failed to load model\n"; return 1; }

    std::vector<float> pcmf32;
    if (!read_wav(audio_path, pcmf32)) { whisper_free(ctx); return 1; }
    const double audio_s = pcmf32.size() / (double)SR;
    std::cout << "audio samples: " << pcmf32.size() << " (" << audio_s << " s)\n";

    // Same decoding style as your original (fast, and closest to how the
    // Khmer model was likely fine-tuned): no timestamps, one segment per chunk.
    whisper_full_params params = whisper_full_default_params(
        USE_BEAM_SEARCH ? WHISPER_SAMPLING_BEAM_SEARCH : WHISPER_SAMPLING_GREEDY);
    if (USE_BEAM_SEARCH) params.beam_search.beam_size = BEAM_SIZE;
    else                 params.greedy.best_of = 1;

    params.print_realtime   = false;
    params.print_progress   = false;
    params.print_timestamps = false;
    params.print_special    = false;
    params.translate        = false;
    params.language         = "km";
    params.detect_language  = false;
    params.n_threads        = N_THREADS;
    params.offset_ms        = 0;
    params.no_context       = true;
    params.single_segment   = true;
    params.no_timestamps    = true;
    params.temperature      = 0.0f;
    params.temperature_inc  = TEMP_FALLBACK ? 0.2f : -1.0f;
    params.suppress_blank   = true;

    // ---- split into chunks and transcribe each ----
    const size_t max_len = (size_t)(MAX_CHUNK_S * SR);
    size_t pos = 0;
    int chunk_idx = 0;
    std::string full_text;

    auto t0 = std::chrono::high_resolution_clock::now();
    while (pos < pcmf32.size()) {
        size_t remaining = pcmf32.size() - pos;
        size_t len = remaining <= max_len ? remaining : (find_cut(pcmf32, pos, pos + max_len) - pos);

        // whisper skips inputs shorter than 1 s; pad with silence
        std::vector<float> chunk(pcmf32.begin() + pos, pcmf32.begin() + pos + len);
        if (chunk.size() < (size_t)(1.1f * SR)) chunk.resize((size_t)(1.1f * SR), 0.0f);

        if (SHRINK_AUDIO_CTX) {
            int need = (int)(chunk.size() / (double)SR * 50.0) + 50; // 50 positions per second
            params.audio_ctx = std::min(need, 1500);
        } else {
            params.audio_ctx = 0;
        }

        int rc = whisper_full(ctx, params, chunk.data(), (int)chunk.size());
        if (rc != 0) { std::cerr << "whisper_full failed rc=" << rc << "\n"; whisper_free(ctx); return 1; }

        std::string raw;
        int n = whisper_full_n_segments(ctx);
        for (int i = 0; i < n; ++i) raw += whisper_full_get_segment_text(ctx, i); // no separator
        std::string piece = sanitize_utf8(raw);
        if (STRIP_LEADING_ASCII && chunk_idx == 0) piece = strip_leading_ascii(piece);

        // trim leading space of piece, then join chunks with a single space
        size_t s = piece.find_first_not_of(' ');
        piece = (s == std::string::npos) ? "" : piece.substr(s);

        std::cout << "[" << (double)pos / SR << "s - " << (double)(pos + len) / SR << "s] " << piece << "\n";
        if (!piece.empty()) {
            if (!full_text.empty()) full_text += " ";
            full_text += piece;
        }

        pos += len;
        ++chunk_idx;
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    std::cout << "\n--- result ---\n" << full_text << "\n--------------\n";

    std::ofstream outfile(output_path, std::ios::binary);
    if (outfile) { outfile << full_text; std::cout << "Result saved to " << output_path << "\n"; }
    else         { std::cerr << "Failed to open " << output_path << " for writing.\n"; }

    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    std::cout << "load  : " << ms(t_load0, t_load1) << " ms\n";
    std::cout << "total : " << ms(t0, t1) << " ms for " << chunk_idx << " chunk(s)\n";
    std::cout << "RTF   : " << ms(t0, t1) / 1000.0 / audio_s << "\n";

    whisper_free(ctx);
    return 0;
}