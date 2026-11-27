# Khmer Speech-to-Text (Whisper small) – Local C++ Guide

This document records the steps to take the Hugging Face model in the Tha-ASR folder, convert it to run in C++ (whisper.cpp), and test it natively.

> **Note on language:** the folder is named Tha-ASR, but the model outputs Khmer script.

## 1. Starting point

Downloaded from Hugging Face:

```text
Tha-ASR/
├── config.json
├── model.safetensors
├── vocab.json / merges.txt / added_tokens.json
├── tokenizer.json / tokenizer_config.json / special_tokens_map.json
├── normalizer.json
├── preprocessor_config.json
└── generation_config.json
```

Architecture: Whisper small (768 hidden size, 12 encoder layers, 12 decoder layers).

## 2. Working folder layout

```text
tha-asr-local/
├── audio/hf.wav                  # 5.7 s Khmer test clip (16 kHz)
└── withc++/
    ├── Tha-ASR/                  # original HF model
    ├── ggml-model.bin            # converted, unquantized (466 MB)
    ├── ggml-km-q4_0.bin          # quantized q4_0  <-- fastest, recommended
    ├── test.cpp                  # C++ implementation
    └── whisper.cpp/              # built from source
```

## 3. Environment (Windows, MSYS2)

Use the MSYS2 UCRT64 shell (not the plain MSYS shell). Windows drive `D:\` becomes `/d/`.

```bash
pacman -Syu
pacman -S git make \
  mingw-w64-ucrt-x86_64-gcc \
  mingw-w64-ucrt-x86_64-cmake \
  mingw-w64-ucrt-x86_64-ninja \
  mingw-w64-ucrt-x86_64-ffmpeg
```

Build whisper.cpp:

```bash
cd /d/JOB/speed-to-text/tha-asr-local/withc++
git clone https://github.com/ggerganov/whisper.cpp
cd whisper.cpp
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Binaries: `build/bin/whisper-cli.exe`, `build/bin/whisper-quantize.exe`.

## 4. Convert and quantize

HF model → ggml (`ggml-model.bin`).

Quantize from the unquantized file (an already-quantized file cannot be quantized again). Run from the `withc++` folder:

```bash
# 1. Convert HF model -> ggml
python whisper.cpp/models/convert-h5-to-ggml.py ./Tha-ASR ./whisper .

# 2. Quantize to q4_0 (fastest)
./whisper.cpp/build/bin/whisper-quantize.exe ggml-model.bin ggml-km-q4_0.bin q4_0
```

## 5. Build and Run Native C++ (test.cpp)

This step replaces the CLI command with a direct C++ implementation. It runs the model in-process, applies the optimized flags, saves the text to a file, and is the exact logic you will wrap for the Flutter FFI bridge later.

### 5.1 Code Overview

Make sure the `test.cpp` file in your `withc++` folder contains the implementation. (Note: The full source code is kept in the file itself. Do not paste it into this README).

Key things the code does:

- Loads the `ggml-km-q4_0.bin` model using `whisper_init_from_file_with_params`.
- Reads `audio/hf.wav` and converts it into a float array.
- Sets Greedy decoding (`params.greedy.best_of = 1`), Khmer language (`params.language = "km"`), and 4 threads (`params.n_threads = 4`).
- **Crucial Speed Flag:** `params.audio_ctx = 400;` (Cuts the 30-second padding down to 8 seconds, halving the encode time).
- Saves the final Khmer string directly to `khmer_result.txt`.

### 5.2 Compile the Code

Because this is a native C++ program, you must link it directly against the static libraries generated when you built whisper.cpp in Step 3.

Run this command from inside the `withc++/` folder:

```bash
g++ -O3 -march=native -std=c++17 -fopenmp -I./whisper.cpp \
    test.cpp \
    ./whisper.cpp/build/src/libwhisper.a \
    ./whisper.cpp/build/ggml/src/ggml.a \
    ./whisper.cpp/build/ggml/src/ggml-base.a \
    ./whisper.cpp/build/ggml/src/ggml-cpu.a \
    -o test.exe
    
```

(Note: `-std=c++17` is required because the code uses modern chrono timers. `-fopenmp` enables multi-threading).

### 5.3 Run the Executable

Ensure your terminal is still in the `withc++/` folder, and run:

```bash
./test.exe
```

### 5.4 Expected Output

The model will load, process the 5.7-second audio clip, and write the text to the file. You should see output very close to this:

```text
audio samples: 91478 (5.71737 s)
--- result ---
សហគមន៍នៅឧត្តរមានជ័យអំពាវនាវឱ្យរដ្ឋាភិបាលជួយការពារដីព្រៃ
--------------
Result saved to khmer_result.txt
load  : 525.222 ms
total : 8850.50 ms
```

`khmer_result.txt`: You will find a new file in your `withc++` folder containing the exact Khmer text.

**Total Time:** Should be around 8.8 seconds. If your time is closer to 15 seconds, double-check that `params.audio_ctx = 400;` is present in your code. Without it, the model processes 30 seconds of silent padding unnecessarily.
