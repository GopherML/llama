# Llama &emsp; [![GoDoc][GoDoc Badge]][GoDoc URL] [![Coverage][Coverage Badge]][Coverage URL] [![CI][CI Badge]][CI URL] [![Go Version][Go Version Badge]][Go Version URL] [![MIT licensed][License Badge]][License URL]

[GoDoc Badge]: https://pkg.go.dev/badge/github.com/GopherML/llama
[GoDoc URL]: https://pkg.go.dev/github.com/GopherML/llama
[Coverage Badge]: https://codecov.io/gh/GopherML/llama/branch/main/graph/badge.svg
[Coverage URL]: https://codecov.io/gh/GopherML/llama
[CI Badge]: https://github.com/GopherML/llama/actions/workflows/ci.yml/badge.svg
[CI URL]: https://github.com/GopherML/llama/actions/workflows/ci.yml
[Go Version Badge]: https://img.shields.io/badge/Go-1.27.3+-00ADD8?logo=go&logoColor=white
[Go Version URL]: go.mod
[License Badge]: https://img.shields.io/badge/license-MIT-blue.svg
[License URL]: LICENSE

![Llama billboard](billboard.webp)

GopherML's Go-native Llama LLM inference runtime built on [`GopherML/neuralnetwork`](https://github.com/GopherML/neuralnetwork).

## Highlights

- **Pure-Go Llama decoder on `GopherML/neuralnetwork v0.21.0`**: Composes `Gather`, `Gemm`/`MatMul`, broadcast arithmetic, reductions, `Sigmoid`, reshape/transpose, and axis `Softmax` into an immutable, concurrency-safe decoder.
- **Complete Llama architecture**: Supports RMSNorm, adjacent-pair RoPE with optional Llama 3 scaling, causal MHA/GQA/MQA, residual blocks, SwiGLU, and tied or untied output projections across Hugging Face safetensors and legacy FP32 checkpoints.
- **Portable CPU, ARM64 NEON, and Metal GPU backends**: Run with zero cgo (`-tags=purego`), default ARM64 NEON SIMD projections, or opt-in Apple Silicon Metal execution (`-tags=metal`).
- **Resident Metal inference & reduced precision**: Execute end-to-end from embedding lookup to classifier logits in one device command per step with `float32`, `float16`, `bfloat16`, `q8_0`, `q4_0`, or `q4_1` weights and `float32`/`float16` KV caches.
- **Pinned numerical parity**: Verified against an independent Python scalar oracle across synthetic MHA/GQA/MQA fixtures and pinned Llama 3.2 1B and TinyStories 260K checkpoints.

**Scope & execution boundaries:** `llama` is a batch-one Go transformer decoder inference library and CLI (`cmd/generate`, `cmd/example`, `cmd/tiny`)—not a training framework, distributed runtime, or HTTP model server. It evaluates both full prefixes (`Forward`) and bounded KV-cached incremental decoding (`Session`) with verified compatibility for pinned Llama 3.2 1B and TinyStories 260K checkpoints; chunked prefill with offsets, sharded checkpoints, additional tokenizer formats, and stochastic sampling remain future work (see [NEEDS.md](NEEDS.md)).

## Install & Build Modes

Requires **Go 1.27.3+** ([go.mod](go.mod)).

```sh
go get github.com/GopherML/llama
```

```sh
# Default build (ARM64 NEON SIMD on darwin/arm64 / linux/arm64, pure-Go fallback elsewhere)
go build ./...

# Portable pure-Go build (disables assembly, external SIMD wrappers, and Metal)
CGO_ENABLED=0 go build -tags=purego ./...

# Apple Silicon Metal GPU build (macOS arm64 with cgo)
CGO_ENABLED=1 go build -tags=metal ./...
```

## Quickstart

### CLI

Run the synthetic FP32 reference decoder immediately with no external model download:

```sh
go run ./cmd/tiny
```

Or generate text from a local Hugging Face Llama 3.2 1B directory:

```sh
go run ./cmd/generate \
  -hf-model-dir "$model_dir" -context 512 \
  -prompt 'The capital of France is' -max-new-tokens 8
```

### Go Decoder API

```go
package main

import (
	"context"
	"fmt"
	"log"

	"github.com/GopherML/llama"
	"github.com/GopherML/neuralnetwork/gpu"
)

func main() {
	// Load a Hugging Face checkpoint on CPU with llama.LoadHFModel,
	// or opt into resident Metal execution with reduced precision:
	decoder, genCfg, err := llama.LoadHFModelMetalAttentionWithOptions(
		context.Background(),
		"/path/to/Llama-3.2-1B",
		512,
		llama.MetalOptions{
			WeightDType:  gpu.BFloat16,
			KVCacheDType: gpu.Float16,
		},
	)
	if err != nil {
		log.Fatal(err)
	}
	defer decoder.Close()

	prompt := []int64{genCfg.BOSID, 791, 6864, 315, 9822, 374} // "The capital of France is"
	tokens, err := decoder.GenerateGreedyCached(prompt, 8, genCfg.StopIDs...)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(tokens)
}
```

## Package & Documentation Map

### Packages & Commands

| Path | Role & Key Surface |
| :--- | :--- |
| `github.com/GopherML/llama` | `Decoder`, `Config`, `Weights`, `Session`, `MetalOptions`, `LoadHFModel`, `LoadHFModelMetal`, `LoadHFModelMetalAttention`, `LoadHFModelMetalAttentionWithOptions`, and `LoadLegacyModel` |
| [cmd/generate](cmd/generate) | CLI for greedy text generation on Hugging Face safetensors (`-hf-model-dir`) and legacy FP32 (`-model`/`-tokenizer`) checkpoints across CPU and Metal backends |
| [cmd/example](cmd/example) | Interactive terminal and piped question-answering demo over a local Hugging Face Llama 3.2 checkpoint |
| [cmd/tiny](cmd/tiny) | Synthetic FP32 reference decoder CLI running checked-in JSON fixtures (`testdata/tiny_gqa.model.json`) with zero downloads |
| [internal/safetensors](internal/safetensors) | Strict single-file safetensors header, tensor inventory, and BF16/F32 payload reader |
| [internal/tokenizer](internal/tokenizer) | Llama 3 BPE (`tokenizer.json`) and legacy `llama2.c` (`tok512.bin`) vocabulary loaders and encoders/decoders |

### Design, Benchmark & Fixture Guides

- **Multi-precision Metal baseline (`v0.17.0`)**: [GPU_BASELINE.md](GPU_BASELINE.md) (paired CPU vs. Metal latency, throughput, `O(1)` KV cache, `MTLComputeCommandEncoder` coalescing, memory accounting, and `Q4_1` measurements).
- **Historical FP32 Metal report (`v0.11.2`)**: [GPU_PERFORMANCE_REPORT.md](GPU_PERFORMANCE_REPORT.md) (LL-04 FP32 CPU vs. Metal profiling, stage attribution, and tolerances).
- **Fixtures & verification recipes**: [testdata/README.md](testdata/README.md) (pinned Llama 3.2 1B download/checksum verification, TinyStories 260K setup, and Python scalar oracle provenance).
- **Roadmap & open work**: [NEEDS.md](NEEDS.md) (tracked follow-up tasks and remaining library scope).

## Architecture & Backend Matrix

| Backend | Build Mode | Target | Precision / Capabilities |
| :--- | :--- | :--- | :--- |
| **Portable purego** | `CGO_ENABLED=0 -tags=purego` | Any Go OS/Arch | FP32 full-prefix (`Forward`) and KV-cached (`Session`) inference with zero cgo |
| **CPU NEON (ARM64)** | Default (`go build`) | `darwin/arm64`, `linux/arm64` (`GOARM64=v8.0+`) | FP32 baseline with ARM64 NEON SIMD projections and parallel causal attention |
| **Metal GPU (Apple Silicon)** | `CGO_ENABLED=1 -tags=metal` | `darwin/arm64` (Apple Silicon) | Opt-in FFN-only (`-ffn-backend metal`) or resident end-to-end (`-attention-backend metal`) with `float32`, `float16`, `bfloat16`, `q8_0`, `q4_0`, `q4_1` weights and `float32`/`float16` KV cache |

## Apple Silicon Benchmarks

Headline paired fresh-process measurements on **Llama 3.2 1B** (Apple M3, 24 GiB unified memory).

### `neuralnetwork v0.13.3` Baseline (Original Multi-Precision Campaign)

| Mode | Device Weights | Sustained Decode | 27–29 Prefill | Shared 2-Lane | Greedy (33 steps) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **CPU NEON FP32 (default)** | — (4.60 GiB host) | 15.0 tok/s (`66.7 ms`) | 386–457 ms | 17.9 tok/s | 33/33 |
| **Metal FP32** | 4.60 GiB | 15.0 tok/s (`66.6 ms`) | 271–291 ms (−30–35%) | 17.4 tok/s | 33/33 |
| **Metal BF16 (native)** | **2.30 GiB (−50%)** | **34.1 tok/s (2.3×)** | **108–115 ms (−72–75%)** | **33.7 tok/s (+90%)** | **33/33** |
| **Metal BF16 + FP16 KV** | **2.30 GiB** (KV −50%) | **33.8 tok/s (2.3×)** | **109–116 ms (−72–73%)** | **35.0 tok/s (+96%)** | **33/33** |
| **Metal Q8_0** | **1.22 GiB (−73%)** | **59.7 tok/s (4.0×)** | **124–132 ms (−68–69%)** | **64.5 tok/s (+261%)** | **33/33** |
| **Metal Q4_0** | **0.65 GiB (−86%)** | **104.9 tok/s (7.0×)** | **137–147 ms (−65–68%)** | **118.0 tok/s (+569%)** | 2/33 (diverges at tok 3) |

### `neuralnetwork v0.17.0` Baseline (Encoder Coalescing, `O(1)` KV Cache & `Q4_1`)

Medians across 3 alternating fresh-process pairs per mode on Apple M3 (`242` dispatches coalesced into `17` encoders; `go test -bench` FP32 CPU `15.53` vs. Metal `18.41` decode-tok/s, `+18.5%`); full methodology and per-stage profiling in [GPU_BASELINE.md](GPU_BASELINE.md) and historical LL-04 FP32 profiling in [GPU_PERFORMANCE_REPORT.md](GPU_PERFORMANCE_REPORT.md):

| Mode | Device Weights | Sustained Decode (pos 6–37) | 27 / 28 / 29 Prefill | Shared 2-Lane | Greedy (33 steps) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **CPU NEON FP32 (pooled)** | — (4.60 GiB heap) | 14.8 tok/s (`66.6–67.8 ms`) | 376–426 ms | 17.8–18.3 tok/s | 33/33 |
| **Metal FP32** | 4.60 GiB | **18.14 tok/s (`54.99 ms`, −16.4%)** | **74.7 / 73.3 / 75.2 ms (−80.0% to −82.2%)** | **18.66 tok/s (+1.7%)** | **33/33** |
| **Metal BF16** | **2.30 GiB (−50.0%)** | **33.99 tok/s (`29.32 ms`, −56.3%)** | **60.7 / 60.1 / 61.1 ms (−84.3% to −85.7%)** | **35.55 tok/s (+98.9%)** | **33/33** |
| **Metal BF16 + FP16 KV** | **2.30 GiB** (`1.19 MiB` KV) | **34.43 tok/s (`28.94 ms`, −56.5%)** | **60.9 / 60.0 / 60.9 ms (−84.1% to −85.6%)** | **35.58 tok/s (+98.1%)** | **33/33** |
| **Metal Q8_0** | **1.22 GiB (−73.4%)** | **59.53 tok/s (`16.70 ms`, −75.0%)** | **45.2 / 45.2 / 45.8 ms** | **64.88 tok/s (+261.6%)** | **33/33** |
| **Metal Q4_1** | **0.72 GiB (−84.4%)** | **97.80 tok/s (`10.13 ms`, −85.0%)** | **43.3 / 43.5 / 43.1 ms (−88.9% to −89.9%)** | **108.14 tok/s (+507.9%)** | 2/33 (3/3 prefill) |
| **Metal Q4_0** | **0.65 GiB (−85.9%)** | **105.82 tok/s (`9.35 ms`, −86.2%)** | **42.4 / 42.5 / 43.1 ms (−89.0% to −90.3%)** | **119.14 tok/s (+564.1%)** | 2/33 (3/3 prefill) |

## Core Runtime Contracts & Usage

### Llama 3.2 1B CLI

Use Go 1.27.3 or later and an authenticated Hugging Face account with access to `meta-llama/Llama-3.2-1B` at revision `4e20de362430cd3b72f300e6b0f18e50e7166e08`. Keep the six snapshot files outside the checkout, set `model_dir` to that directory, and set `reference_python` to the local Python interpreter used for snapshot verification ([pinned download and verification recipe](testdata/README.md#llama-32-1b-transformers-reference)).

From the repository root, check the snapshot against the manifest and generate an eight-token continuation:

```sh
"$reference_python" -B testdata/generate_llama32_reference.py \
  --model-dir "$model_dir" --verify-only

bin_dir=$(mktemp -d)
go build -o "$bin_dir/generate" ./cmd/generate
"$bin_dir/generate" \
  -hf-model-dir "$model_dir" -context 512 \
  -prompt 'The capital of France is' -max-new-tokens 8
```

Hugging Face mode prefills the prompt once and decodes with an FP32 KV cache. For the full-prefix numerical baseline, pass `-uncached` to the same command:

```sh
"$bin_dir/generate" -uncached \
  -hf-model-dir "$model_dir" -context 512 \
  -prompt 'The capital of France is' -max-new-tokens 8
```

Both modes print this continuation with one leading space and a trailing newline:

```text
 Paris. It is the most populous city
```

`-context` defaults to 512 in Hugging Face mode and must be positive and within the model's advertised limit. The encoded prompt, including BOS, shares this cap with the generated tokens. Generation stops before a selected stop token from the checkpoint metadata. A zero budget or full-context prompt prints an empty line. Use `-model` and `-tokenizer` together for legacy mode.

For the cgo-disabled CPU build, run the same cached command with this binary:

```sh
CGO_ENABLED=0 go build -tags=purego -o "$bin_dir/generate-purego" ./cmd/generate
"$bin_dir/generate-purego" \
  -hf-model-dir "$model_dir" -context 512 \
  -prompt 'The capital of France is' -max-new-tokens 8
```

### Metal FFN, Attention, KV Cache & Reduced Precision

#### Experimental Metal FFN

On Apple Silicon macOS, build with cgo and the `metal` tag and request the Metal FFN explicitly:

```sh
CGO_ENABLED=1 GOWORK=off go build -tags=metal -o "$bin_dir/generate-metal" ./cmd/generate
"$bin_dir/generate-metal" -ffn-backend metal \
  -hf-model-dir "$model_dir" -context 512 \
  -prompt 'The capital of France is' -max-new-tokens 8
```

The default `-ffn-backend cpu` uses the existing FFN implementation. Both backend choices work with `-uncached`. An explicit Metal request returns an availability error if the build uses `purego`, disables cgo, or cannot open a Metal device. Use the untagged build for a host-only run; ordinary tensor products, including the default FFN projections, can independently dispatch to Metal in a tagged build.

The Metal option keeps each layer's three FP32 FFN weight matrices on one logical device. The 1B checkpoint uses 192 MiB per layer and 3 GiB across 16 layers for those weights. The loader retains one representation of each FFN weight and copies one converted matrix at a time. Each layer uploads normalized rows, runs gate/up, SwiGLU, and down in one command, then downloads the result for the residual addition. The FP32 KV cache remains session-owned host storage. The layer crossings and model uploads contribute to latency.

#### Experimental Metal Attention, KV Cache, and Reduced Precision

Add `-attention-backend metal` to the Metal FFN command for resident GPU inference. Each step uses one device command from embedding lookup through the transformer blocks and final classifier. Opt into reduced-precision weights (`float32`, `float16`, `bfloat16`, `q8_0`, `q4_0`, `q4_1`) and optional `float16` KV cache storage with `-metal-weight-dtype` and `-metal-kv-dtype`:

```sh
# Resident FP32 Metal (preserves FP32 baseline)
"$bin_dir/generate-metal" -ffn-backend metal -attention-backend metal \
  -hf-model-dir "$model_dir" -context 512 \
  -prompt 'The capital of France is' -max-new-tokens 8

# Native BF16 direct upload (recommended GPU mode: 2.3x CPU decode, 50% memory, exact greedy)
"$bin_dir/generate-metal" -ffn-backend metal -attention-backend metal \
  -metal-weight-dtype bfloat16 -metal-kv-dtype float16 \
  -hf-model-dir "$model_dir" -context 512 \
  -prompt 'The capital of France is' -max-new-tokens 8

# Host-packed Q8_0 (4.0x CPU decode, 1.22 GiB device, exact 33/33 greedy),
# Q4_1 (0.72 GiB device, 97.8 tok/s on v0.17.0), or Q4_0 (0.65 GiB device, 7.0x CPU)
"$bin_dir/generate-metal" -ffn-backend metal -attention-backend metal \
  -metal-weight-dtype q8_0 \
  -hf-model-dir "$model_dir" -context 512 \
  -prompt 'The capital of France is' -max-new-tokens 8
```

`-uncached` recomputes each prefix with the same device operations and temporary caches. Cached generation keeps a private device history per session and downloads one final logit row per step. The host checks the row for finite values before the session publishes its new history. Greedy selection and stop tokens use the same policy as the CPU decoder. In the `v0.13.3` baseline, two device slots per layer preserve the prior history on failure and require a device-side prefix copy at each append; updated `v0.17.0` runs use an `O(1)` in-place KV cache slot (see [GPU_BASELINE.md](GPU_BASELINE.md)).

In Go, use `LoadHFModelMetalAttention` (FP32) or `LoadHFModelMetalAttentionWithOptions` with `MetalOptions{WeightDType, KVCacheDType}`. Call `Session.Close` when a cached session is finished, and `Decoder.Close` to release the model and any remaining device caches. `Forward` returns every logit row for diagnostics. `ForwardWithTrace` requires attention probabilities and is available through the CPU and FFN-only modes. The Metal loader uploads tied embedding and classifier weights once into a shared allocation (including `Q8_0`/`Q4_0`/`Q4_1` via `Scope.GatherRows` dequantization).

CPU remains the default and authoritative baseline; Metal is explicitly opt-in. Requesting Metal on non-Darwin, `CGO_ENABLED=0`, `purego`, or Metal-unavailable hosts returns an explicit availability error rather than silently falling back to CPU. See [Apple Silicon Benchmarks](#apple-silicon-benchmarks), [GPU_BASELINE.md](GPU_BASELINE.md), and [GPU_PERFORMANCE_REPORT.md](GPU_PERFORMANCE_REPORT.md) for full reproducibility data, memory accounting, stage attribution, and tolerances.

### Interactive Terminal Mode

Run the interactive example with the same verified model directory:

```sh
go run ./cmd/example -hf-model-dir "$model_dir"
```

Type a question such as `What is the capital of France?` and press Enter, or press Ctrl-D to exit. The example loads the model once and treats each question as a fresh completion. It also accepts one question per line from a pipe. Use `-max-new-tokens` to change the answer budget, which defaults to 16.

### TinyStories 260K & Synthetic Numerical CLI

#### TinyStories 260K

From this directory, with Go 1.27.3 or later, download the pinned FP32 checkpoint and its matching 512-piece vocabulary into a temporary directory and verify both SHA-256 checksums before running:

```sh
artifact_dir=$(mktemp -d)
model_path="$artifact_dir/stories260K.bin"
tokenizer_path="$artifact_dir/tok512.bin"
artifact_url=https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K

curl -fL -o "$model_path" "$artifact_url/stories260K.bin"
curl -fL -o "$tokenizer_path" "$artifact_url/tok512.bin"
printf '%s  %s\n' \
  b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696 "$model_path" \
  037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312 "$tokenizer_path" \
  | shasum -a 256 -c
```

```sh
go run ./cmd/generate \
  -model "$model_path" -tokenizer "$tokenizer_path" \
  -prompt 'Once upon a time' -max-new-tokens 16

CGO_ENABLED=0 go run -tags=purego ./cmd/generate \
  -model "$model_path" -tokenizer "$tokenizer_path" \
  -prompt 'Once upon a time' -max-new-tokens 16
```

Both CPU builds print the continuation followed by a newline:

```text
, there was a little girl named Lily. She loved to play
```

`-max-new-tokens` defaults to 16. The encoded prompt, including its initial BOS token, and the generated tokens share this checkpoint's 512-token context. A prompt longer than 512 tokens is an error. Generation stops at the first BOS prediction or when either token limit is reached. A full-context prompt or a zero budget prints an empty line. An empty `-prompt` starts from BOS alone.

#### Synthetic Numerical CLI (`cmd/tiny`)

From this directory, with Go 1.27.3 or later:

```sh
go run ./cmd/tiny
go run ./cmd/tiny -tokens 1,4,2
CGO_ENABLED=0 go run -tags=purego ./cmd/tiny
```

The command loads `testdata/tiny_gqa.model.json` and prints the last position's logits and greedy next-token ID. Its synthetic vocabulary has no text tokenizer; these IDs demonstrate arithmetic, not language quality. `-model` selects another synthetic fixture in the same JSON schema.

### Decoder API

```go
func evalPrefix(config llama.Config, weights llama.Weights) (*tensor.Tensor, error) {
	decoder, err := llama.NewDecoder(config, weights)
	if err != nil {
		return nil, err
	}
	return decoder.Forward([]int64{1, 4, 2})
}
```

- **Weights & construction**: `Weights` contains row-major FP32 slices with matrices shaped `[output,input]`. `NewDecoder` validates shapes and finite values and copies all weight payloads. With `TieEmbeddings`, leave `Weights.Output` empty so the embedding tensor supplies the output projection.
- **Full-prefix inference**: `Forward` accepts a nonempty prefix of at most `MaxContext` token IDs, each in `[0,VocabSize)`. Every call starts positions at zero and recomputes the entire prefix. The decoder holds only immutable weights, so separate calls may run concurrently; outputs belong to each call and survive later calls. Callers synchronize writes to token slices and returned tensors.
- **Tracing**: `ForwardWithTrace` additionally returns named intermediate tensors for numerical comparison, including embeddings, each block's normalized inputs, Q/K/V, rotated Q/K, attention probabilities and merged output, residuals, gate/up projections, SwiGLU output, block output, final hidden state, and logits (`trace["logits"]` is the returned logits tensor). Errors return no partial result.
- **KV-cached sessions**: `decoder.NewSession(capacity)` allocates bounded KV storage for a prompt and its continuation. Call `Prefill(tokens)` once to get the final prompt logit row, then `Decode(token)` for each subsequent token. Both methods return caller-owned rows. `Position()` counts committed tokens and gives the next absolute position; a failed step leaves that position intact so it can be retried, and `Reset()` discards the history for a new prompt. Separate sessions can share the same decoder concurrently; callers synchronize use of each session.
- **Greedy generation**: `decoder.GenerateGreedyCached(prompt, maxNewTokens, stopIDs...)` handles prefill, incremental decode, and greedy selection for a caller-owned continuation. `decoder.GenerateGreedy` uses full-prefix execution with the same token budget, stop IDs, and lowest-ID tie break.
- **Metal & cancellation**: For an explicit Metal FFN, use `LoadHFModelMetal(ctx, dir, maxContext)` and call `decoder.Close()` when finished. Each active inference call owns its Metal scratch and releases it before returning, while forward and session outputs remain caller-owned and `ForwardWithTrace` downloads the requested FFN intermediates. `ForwardContext`, `PrefillContext`, and `DecodeContext` support cancellation; a canceled cached step leaves the committed position intact, and a submitted command drains before the canceled call returns.

### Numerical Checks & Execution Scope

Three frozen synthetic models cover MHA, GQA, MQA, head widths 2/4/6, irregular FFN widths, one/two layers, tied/untied output weights, and single/multiple token prefixes. Tests compare every traced intermediate and logits against an independent Python standard-library scalar oracle. Inputs are binary32; reference calculations use binary64, `math.fsum`, and complex rotary arithmetic. The FP32 tolerance is `abs(actual-reference) <= 2e-5 + 2e-5*abs(reference)`.

Tests also check causal prefix equivalence, future-token isolation, constructor copying, retained outputs, concurrent calls, invalid models/tokens, and context limits. Go tests use checked-in JSON and need neither Python nor network access once Go dependencies are cached. See [testdata/README.md](testdata/README.md).

Full-prefix and prefill paths copy head reshapes, expand KV heads for GQA, and materialize full attention-score matrices. Single-token decode reads its session's populated cache directly and uses one score row of scratch storage. Configuration checks that tensor and cache sizes fit their integer indices.

### CPU Performance Progression

The pinned prompt encodes to six tokens, including BOS. The eight-token output budget uses one prefill and seven decode calls. The runtime cap is 512, and the cache allocates 13 positions because the last selected token requires no decode. The FP32 model payload estimate is 4,943,257,600 bytes and the KV payload estimate is 851,968 bytes. Peak RSS covers the full benchmark process, including loader scratch, tokenizer, temporary tensors, and Go runtime overhead.

#### Optimization Pass 8 (Go 1.27.3)

`neuralnetwork v0.10.18` uses an eight-column ARM64 NEON tile for ordered FP32 single-row projection. It preserves the original weight layout, ascending accumulation order, and worker policy. The measurements use the pinned Llama 3.2 1B fixture on Apple M3 with `GOMAXPROCS=8`.

| Workload | v0.10.17 median | v0.10.18 median | Median paired change |
| :--- | ---: | ---: | ---: |
| Sustained decode latency | 80.50 ms/token | 69.49 ms/token | −13.7% |
| Sustained decode throughput | 12.42 tokens/s | 14.39 tokens/s | +15.9% |
| Two-session sustained decode | 15.27 tokens/s | 17.28 tokens/s | +13.2% |
| Cached eight-token generation | 0.731 s | 0.671 s | −8.8% |
| Primary TTFT | 174.8 ms | 179.1 ms | +2.2% |

Sustained and concurrent decode improved in all seven pairs. Cached generation improved in all 12. TTFT varied across runs, and the 27-, 28-, and 29-token prefill guards stayed within the 5% threshold at the paired median. The pinned logit, continuation, and CLI output checks passed.

#### Optimization Pass 7 (Go 1.27.3)

`neuralnetwork v0.10.17` processes one- and two-row FP32 prefill remainders in the same output-column shards as complete three-row groups. The one-row tile reuses the existing kernel, and the two-row tile shares weight loads while preserving ascending FP32 accumulation.

| Workload | v0.10.16 median | v0.10.17 median | Median paired change |
| :--- | ---: | ---: | ---: |
| 28-token prefill | 1.616 s | 0.752 s | −53.6% |
| 29-token prefill | 2.575 s | 0.849 s | −67.2% |
| Primary TTFT | 0.1845 s | 0.1840 s | +2.5% |
| Primary cached generation | 0.736 s | 0.739 s | +0.7% |
| Sustained decode | 12.50 tokens/s | 12.27 tokens/s | +1.8% |

On Apple M3 with `GOMAXPROCS=8`, both remainder workloads were faster in all five pairs. The 29-token block projections fell from 2.407 to 0.618 s in the timing probes. Across three profiled 29-token prefills, the prior 3.93 sampled CPU seconds in the scalar loop fell to 0.38 s in the two-row tile. Primary and sustained decode effects were inconclusive across 12 and seven pairs. The 27-token and concurrent guards had paired median changes of −0.4% and +0.4%. All pinned continuation and supplemental logit checks matched. [Baseline, benchmark commands, and upstream handoff](https://github.com/GopherML/llama/blob/f01bb94917c6e5ecef55876b21ed2a724d351a0a/NEURALNETWORK_OPTIMIZATION_HANDOFF.md#llama-validation)

#### Optimization Pass 6 (Go 1.27.3)

`neuralnetwork v0.10.16` parallelizes complete three-row groups in host FP32 projections, partitioning output columns across up to eight workers. Twelve alternating pairs used the pinned six-token prompt and eight-token continuation on Apple M3 with `GOMAXPROCS=8`. Each fresh process timed one generation with zero inference warm-ups.

| Metric | v0.10.15 median (range) | v0.10.16 median (range) | Median paired change |
| :--- | ---: | ---: | ---: |
| First token (s) | 0.647 (0.627–1.398) | 0.213 (0.175–1.503) | −66.2% |
| Cached generation (s/op) | 1.237 (1.183–2.994) | 1.020 (0.721–2.613) | −36.3% |
| Output (tokens/s) | 6.47 (2.67–6.76) | 8.34 (3.06–11.10) | +56.9% |
| Bytes/op | 131,219,668 (131,204,256–131,233,256) | 131,316,912 (131,312,336–131,339,624) | +0.08% |
| Allocs/op | 38,984 (38,957–39,013) | 39,888 (39,880–39,930) | +2.32% |
| Process wall (s) | 4.399 (4.181–7.026) | 4.132 (3.764–5.814) | −11.0% |
| Peak RSS (GiB) | 6.373 (5.347–6.375) | 6.353 (5.457–6.374) | −0.10% |

First-token latency was lower in ten pairs. Cached generation was faster in nine, with paired changes from −47.2% to +115.2%. The 29-token prefill fell from 5.183 to 3.149 s at the median and improved in all five pairs. Sustained decode was inconclusive across seven 32-step pairs. Both builds produced the same continuation and supplemental FP32 logit hashes.

The median wall time spent in the six-row block projections fell from 0.621 to 0.150 s across three timing pairs, including one slower release run. Across six profiled primary prefills, those kernels sampled 2.12 s of CPU before and 1.47 s after. In the release's 29-token profile, complete three-row groups accounted for 45.6% of prefill CPU and the two scalar remainder rows accounted for 37.3%. [Benchmark reproduction and initial baseline](https://github.com/GopherML/llama/blob/422bfa41277d9135c5badcd803320de8f43585fe/NEURALNETWORK_OPTIMIZATION_HANDOFF.md#llama-validation)

#### Optimization Pass 5 (Go 1.27.3)

`neuralnetwork v0.10.15` splits large single-row FP32 projections into independent output-column ranges. Each range uses the same ordered dot product. Seven alternating pairs ran the pinned six-token prompt and eight-token generation on an Apple M3 with macOS 26.5.2, Go 1.27.3, default tags, and `GOMAXPROCS=8`. Each fresh process timed one generation with zero inference warm-ups.

| Metric | v0.10.14 median (range) | v0.10.15 median (range) | Median paired change |
| :--- | ---: | ---: | ---: |
| First token (s) | 0.6935 (0.6718–0.7442) | 0.6321 (0.6289–1.7570) | −9.2% |
| Prefill (s) | 0.6934 (0.6717–0.7441) | 0.6320 (0.6288–1.7570) | −9.2% |
| Decode (s/token) | 0.3360 (0.3311–0.3469) | 0.0800 (0.0769–0.0920) | −76.4% |
| Decode (tokens/s) | 2.977 (2.882–3.020) | 12.50 (10.87–13.00) | +322.9% |
| Cached generation (s/op) | 3.0455 (3.0055–3.1727) | 1.2106 (1.1672–2.4013) | −60.7% |
| Output (tokens/s) | 2.627 (2.522–2.662) | 6.608 (3.332–6.854) | +154.4% |
| B/op | 130,645,272 (130,639,952–130,645,464) | 131,218,704 (131,209,480–131,230,192) | +0.44% |
| Allocs/op | 33,675 (33,669–33,678) | 38,986 (38,962–39,011) | +15.8% |
| Process wall (s) | 6.131 (6.069–6.336) | 4.325 (4.214–7.479) | −29.8% |
| Peak RSS (GiB) | 6.372 (6.372–6.373) | 6.373 (5.734–6.374) | +0.01% |

Decode and cached generation were faster in all seven pairs. First-token time was lower in six pairs and rose to 1.757 s in the other. In three separate 32-step sustained decode pairs, the median rose from 2.95 to 12.64 tokens/s with identical continuation IDs and final FP32 logits. Two concurrent sessions sharing one decoder reached 14.67 aggregate tokens/s, up from 5.98. The 29-token prefill benchmark retained its exact logit digest. Its three elapsed pairs favored v0.10.15 by 1.1% to 25.5%. The final classifier is the only projection in that workload that uses the new path.

Timing GEMM calls across 64 decode steps put total projection wall time at 21.32 s before and 4.86 s after. The labeled decode profile, including workers, sampled 16.13 s of single-row kernel self time before and 12.94 s after. Whole-process CPU samples rose from 21.38 s to 24.36 s across six primary generations. The release attributed 5.71 s to scheduler stacks. Default and purego fixtures matched, including the Transformers checks, cached/full-prefix parity, and byte-identical CLI output. [Benchmark reproduction](https://github.com/GopherML/llama/blob/c49966b8b45509d5d0882372531addac0c72a28c/NEURALNETWORK_OPTIMIZATION_HANDOFF.md#llama-validation)

#### Optimization Pass 3 (Go 1.27.3)

The `neuralnetwork` CPU kernel tiles four output columns for three-input-row FP32 projections. On the pinned workload, median time to first token fell from 1.870 to 0.693 s, and cached generation fell from 4.917 to 3.025 s/op.

#### Optimization Pass 2 (Go 1.27.3)

`neuralnetwork v0.10.12` computes four output columns together for single-row FP32 projections while preserving each output's accumulation order. The comparison ran `BenchmarkLlama32CachedGeneration` on Go 1.27.3 for both builds on an Apple M3 with 24 GB RAM, macOS 26.5.2 (25F84) darwin/arm64, `GOARM64=v8.0`, `CGO_ENABLED=1`, default build tags, and `GOMAXPROCS=8`. Five trials per version ran in alternating order, with one operation per fresh process and zero inference warm-ups. Peak RSS came from macOS `wait4`.

| Median metric | v0.10.11 | v0.10.12 | Change |
| :--- | ---: | ---: | ---: |
| Prefill / first token (s) | 2.029 | 1.827 | −10.0% |
| Decode (s/token) | 1.117 | 0.327 | −70.8% |
| Decode (tokens/s) | 0.8950 | 3.062 | +242.1% |
| Cached generation (s/op) | 10.102 | 4.107 | −59.35% |
| Cached generation (output tokens/s) | 0.7919 | 1.948 | +146.0% |
| Generation bytes/op | 198,718,008 | 198,718,008 | 0% |
| Generation allocs/op | 39,866 | 39,866 | 0% |
| Benchmark process wall (s) | 13.530 | 7.164 | −47.0% |
| Benchmark process peak RSS (GiB) | 6.373 | 6.373 | Overlapping ranges |

Cached generation ranged from 9.703–10.532 s with v0.10.11 and 4.050–4.187 s with v0.10.12. In separate profiles, sampled CPU self time in the single-row product fell from 5.51 s to 1.74 s. [Pass 2 reproduction and profile findings](https://github.com/GopherML/llama/blob/aea6cf43c2e2e25592824693259fded2cac11a2e/NEURALNETWORK_OPTIMIZATION_HANDOFF.md)

#### Optimization Pass 1 (Go 1.27.2)

The comparison uses `BenchmarkLlama32CachedGeneration` on Go 1.27.2, macOS 26.5.2 (25F84) darwin/arm64, Apple M3 (4 performance and 4 efficiency cores), 24 GB RAM, `CGO_ENABLED=1`, default build tags, and `GOMAXPROCS=8`. Both builds use the same Llama source. Dependency pins and checksums come from their respective commits. Each version runs five times in alternating order, with one operation per fresh process and zero inference warm-ups. Each trial verifies the snapshot first, so the load measurements can benefit from the filesystem cache.

```sh
git show 486be90:go.mod >"$bin_dir/v0.10.10.mod"
git show 486be90:go.sum >"$bin_dir/v0.10.10.sum"
git show c49d1d3:go.mod >"$bin_dir/v0.10.11.mod"
git show c49d1d3:go.sum >"$bin_dir/v0.10.11.sum"
for version in v0.10.10 v0.10.11; do
  GOTOOLCHAIN=go1.27.2 CGO_ENABLED=1 go test -mod=readonly \
    -modfile="$bin_dir/$version.mod" -c -o "$bin_dir/llama-$version.test" .
done
for trial in 1 2 3 4 5; do
  if [ "$((trial % 2))" -eq 1 ]; then
    first_version=v0.10.10 second_version=v0.10.11
  else
    first_version=v0.10.11 second_version=v0.10.10
  fi
  for version in "$first_version" "$second_version"; do
    LLAMA_32_1B_MODEL_DIR="$model_dir" GOMAXPROCS=8 \
      /usr/bin/time -l "$bin_dir/llama-$version.test" -test.run '^$' \
      -test.bench '^BenchmarkLlama32CachedGeneration$' -test.benchtime 1x \
      -test.benchmem -test.timeout 15m -test.v
  done
done
```

`model-load-s` measures checkpoint loading. `tokenizer-setup-s` covers tokenizer loading and prompt encoding. Cache allocation is reported separately. Prefill returns the final prompt logit row, and first-token time adds greedy selection. Decode throughput counts only the seven predictions after prefill, including greedy selection. The generation timer includes session allocation and suffix decoding. Process wall time and peak RSS also include checkpoint hashing, model loading, and tokenizer setup. RSS for this comparison came from macOS `wait4`, which is also used by `/usr/bin/time -l`.

| Median metric | v0.10.10 | v0.10.11 | Change |
| :--- | ---: | ---: | ---: |
| Prefill / first token (s) | 18.620 | 2.085 | −88.8% |
| Decode (s/token) | 4.054 | 1.119 | −72.4% |
| Decode (tokens/s) | 0.2466 | 0.8940 | +262.5% |
| Cached generation (s/op) | 47.213 | 10.222 | −78.4% |
| Cached generation (output tokens/s) | 0.1694 | 0.7827 | +361.9% |
| Generation bytes/op | 198,717,800 | 198,717,992 | <0.01% |
| Generation allocs/op | 39,863 | 39,866 | <0.01% |
| Benchmark process wall (s) | 51.076 | 13.317 | −73.9% |
| Benchmark process peak RSS (GiB) | 6.23 | 6.37 | Overlapping ranges |

Cached generation ranged from 46.03–47.27 s with v0.10.10 and 9.82–10.81 s with v0.10.11. Model-load times ranged from 1.81–2.87 s and 1.83–2.58 s, respectively. The sample ranges for peak RSS were 5.74–6.37 GiB and 5.80–6.37 GiB.

In separate CPU profiles, self time in the right-transposed product and its three-row helper fell from 37.85 s to 7.18 s. The new kernel walks contiguous weight rows and reuses each weight load for three input rows during prefill. [Pass 1 baseline profile and handoff](https://github.com/GopherML/llama/blob/486be9000a14aeca45c9d8a58922983287ff7d8f/NEURALNETWORK_OPTIMIZATION_HANDOFF.md)

## GopherML Ecosystem

| Repository | Role |
| :--- | :--- |
| [`GopherML/neuralnetwork`](https://github.com/GopherML/neuralnetwork) | Core pure-Go compute, tensor, NEON CPU, and Apple Silicon Metal GPU engine |
| [`GopherML/onnx`](https://github.com/GopherML/onnx) | Go-native ONNX inference runtime and graph compiler |
| [`GopherML/llama`](https://github.com/GopherML/llama) | Llama LLM inference runtime for Go (CPU NEON & resident Metal GPU) |
| [`GopherML/bag`](https://github.com/GopherML/bag) | Bag-of-Words NLP classifier and CLI |

## Development & License

Standard verification commands:

```sh
go test ./...
CGO_ENABLED=0 go test -tags=purego ./...
CGO_ENABLED=1 GOWORK=off METAL_DEVICE_WRAPPER_TYPE=1 go test -tags=metal ./...
go test -race ./...
go vet ./...
```

Licensed under the [MIT License](LICENSE).
