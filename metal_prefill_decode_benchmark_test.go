//go:build darwin && arm64 && cgo && metal && !purego

package llama

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"testing"
	"time"

	"github.com/GopherML/neuralnetwork/gpu"
)

var llama32_1BScaleConfig = Config{
	VocabSize:     128256,
	Dim:           2048,
	Layers:        16,
	Heads:         32,
	KVHeads:       8,
	FFNDim:        8192,
	MaxContext:    2048,
	NormEpsilon:   1e-5,
	RopeTheta:     500000,
	TieEmbeddings: true,
}

func makeSyntheticScaleDecoder(b *testing.B, config Config, opts MetalOptions) (*Decoder, uint64) {
	b.Helper()
	resolved, err := opts.resolve()
	if err != nil {
		b.Fatal(err)
	}
	device, err := gpu.OpenDefault()
	if err != nil {
		if errors.Is(err, gpu.ErrUnavailable) {
			b.Skip(err)
		}
		b.Fatal(err)
	}
	model := &metalModel{
		device:       device,
		attention:    true,
		weightDType:  resolved.WeightDType,
		kvCacheDType: resolved.KVCacheDType,
	}
	b.Cleanup(func() {
		if closeErr := model.close(); closeErr != nil {
			b.Error(closeErr)
		}
	})
	if err = model.loadRotary(context.Background(), config); err != nil {
		b.Fatal(err)
	}

	// Build a single reusable pattern buffer for fast, finite tensor initialization.
	// Using neuralnetwork's own encoder guarantees exact block layouts for quantized types.
	patternCache := make(map[gpu.DType][]byte)
	getPattern := func(dtype gpu.DType) []byte {
		if pat, ok := patternCache[dtype]; ok {
			return pat
		}
		if dtype == gpu.Float32 {
			const n = 32
			vals := make([]float32, n)
			for i := range vals {
				vals[i] = float32(0.005 * math.Sin(float64(i+1)*0.37))
			}
			t, tErr := device.NewFloat32([]int64{1, n})
			if tErr != nil {
				b.Fatal(tErr)
			}
			defer t.Close()
			if tErr = t.Upload(vals); tErr != nil {
				b.Fatal(tErr)
			}
			raw := make([]byte, t.Bytes())
			if tErr = t.DownloadBytesInto(raw); tErr != nil {
				b.Fatal(tErr)
			}
			patternCache[dtype] = raw
			return raw
		}
		const n = 32
		vals := make([]float32, n)
		for i := range vals {
			vals[i] = float32(0.005 * math.Sin(float64(i+1)*0.37))
		}
		t, tErr := device.NewTensorWithDType([]int64{1, n}, dtype)
		if tErr != nil {
			b.Fatal(tErr)
		}
		defer t.Close()
		if tErr = t.UploadFloat32As(vals); tErr != nil {
			b.Fatal(tErr)
		}
		raw := make([]byte, t.Bytes())
		if tErr = t.DownloadBytesInto(raw); tErr != nil {
			b.Fatal(tErr)
		}
		patternCache[dtype] = raw
		return raw
	}

	normVals := make([]float32, config.Dim)
	for i := range normVals {
		normVals[i] = 1.0
	}

	var reusableBytes []byte
	var weightBytes uint64
	allocPattern := func(shape []int64, dtype gpu.DType) *gpu.Tensor {
		t, tErr := device.NewTensorWithDType(shape, dtype)
		if tErr != nil {
			b.Fatal(tErr)
		}
		size := int(t.Bytes())
		if cap(reusableBytes) < size {
			reusableBytes = make([]byte, size)
		}
		buf := reusableBytes[:size]
		pat := getPattern(dtype)
		for off := 0; off < size; off += len(pat) {
			copy(buf[off:], pat)
		}
		if tErr = t.UploadBytes(buf); tErr != nil {
			_ = t.Close()
			b.Fatal(tErr)
		}
		model.weights = append(model.weights, t)
		weightBytes += t.Bytes()
		return t
	}
	allocNorm := func() *gpu.Tensor {
		t, tErr := model.upload([]int64{config.Dim}, normVals)
		if tErr != nil {
			b.Fatal(tErr)
		}
		weightBytes += t.Bytes()
		return t
	}

	// Free reusableBytes as soon as construction finishes so GC pressure is low during benchmark.
	_ = bytes.MinRead
	projDType := resolved.WeightDType
	packed := model.packQuantized()
	headWidth := config.Dim / config.Heads
	kvDim := config.KVHeads * headWidth

	decoder := &Decoder{
		config: config,
		blocks: make([]blockWeights, config.Layers),
		metal:  model,
	}
	decoder.metalEmbedding = allocPattern([]int64{config.VocabSize, config.Dim}, projDType)
	decoder.metalOutput = decoder.metalEmbedding
	decoder.metalNorm = allocNorm()

	for i := range decoder.blocks {
		bWeight := &decoder.blocks[i]
		bWeight.metalAttention.attentionNorm = allocNorm()
		bWeight.metalAttention.ffnNorm = allocNorm()
		if packed {
			bWeight.metalAttention.qkv = allocPattern([]int64{config.Dim + 2*kvDim, config.Dim}, projDType)
			bWeight.metal.gateUp = allocPattern([]int64{2 * config.FFNDim, config.Dim}, projDType)
		} else {
			bWeight.metalAttention.q = allocPattern([]int64{config.Dim, config.Dim}, projDType)
			bWeight.metalAttention.k = allocPattern([]int64{kvDim, config.Dim}, projDType)
			bWeight.metalAttention.v = allocPattern([]int64{kvDim, config.Dim}, projDType)
			bWeight.metal.gate = allocPattern([]int64{config.FFNDim, config.Dim}, projDType)
			bWeight.metal.up = allocPattern([]int64{config.FFNDim, config.Dim}, projDType)
		}
		bWeight.metalAttention.o = allocPattern([]int64{config.Dim, config.Dim}, projDType)
		bWeight.metal.down = allocPattern([]int64{config.Dim, config.FFNDim}, projDType)
	}
	reusableBytes = nil
	return decoder, weightBytes
}

func makePromptTokens(n int, vocabSize int64) []int64 {
	tokens := make([]int64, n)
	for i := range tokens {
		tokens[i] = int64((i*31 + 7) % int(vocabSize))
	}
	return tokens
}

func kvCacheBytesForContext(config Config, dtype gpu.DType, seqLen int64) uint64 {
	if dtype == 0 {
		dtype = gpu.Float32
	}
	headWidth := uint64(config.Dim / config.Heads)
	kvDim := uint64(config.KVHeads) * headWidth
	return 2 * uint64(config.Layers) * uint64(seqLen) * kvDim * dtype.Bytes()
}

// BenchmarkMetalLlama32ScalePrefill benchmarks synthetic Llama-3.2-1B-scale
// prefill latency and throughput at prompt lengths 64, 128, 256, and 512 across
// Q4_0, Q4_1, Q8_0, FP16, and FP32 weights.
func BenchmarkMetalLlama32ScalePrefill(b *testing.B) {
	dtypes := []gpu.DType{gpu.Q4_0, gpu.Q4_1, gpu.Q8_0, gpu.Float16, gpu.Float32}
	promptLens := []int{64, 128, 256, 512}
	for _, dtype := range dtypes {
		b.Run(dtype.String(), func(b *testing.B) {
			decoder, weightBytes := makeSyntheticScaleDecoder(b, llama32_1BScaleConfig, MetalOptions{
				WeightDType:  dtype,
				KVCacheDType: gpu.Float32,
			})
			for _, promptLen := range promptLens {
				b.Run(fmt.Sprintf("p%d", promptLen), func(b *testing.B) {
					tokens := makePromptTokens(promptLen, llama32_1BScaleConfig.VocabSize)
					session, err := decoder.NewSession(int64(promptLen))
					if err != nil {
						b.Fatal(err)
					}
					b.Cleanup(func() { _ = session.Close() })

					// Warmup prefill + allocate scratch.
					if _, err = session.Prefill(tokens); err != nil {
						b.Fatal(err)
					}

					b.ReportAllocs()
					var elapsed time.Duration
					b.ResetTimer()
					for b.Loop() {
						session.Reset()
						start := time.Now()
						if _, err = session.Prefill(tokens); err != nil {
							b.Fatal(err)
						}
						elapsed += time.Since(start)
					}
					b.StopTimer()
					sec := elapsed.Seconds()
					b.ReportMetric(1000*sec/float64(b.N), "ms/op")
					b.ReportMetric(float64(promptLen*b.N)/sec, "prefill-tok/s")
					b.ReportMetric(float64(weightBytes)/1e9/(sec/float64(b.N)), "weight-GB/s")
				})
			}
		})
	}
}

// BenchmarkMetalLlama32ScaleDecode benchmarks synthetic Llama-3.2-1B-scale
// sustained single-token decode across Q4_0, Q4_1, Q8_0, FP16, and FP32 weights,
// reporting tok/s, ms/op, and estimated DRAM GB/s.
func BenchmarkMetalLlama32ScaleDecode(b *testing.B) {
	const promptLen = 64
	const decodeSteps = 16
	dtypes := []gpu.DType{gpu.Q4_0, gpu.Q4_1, gpu.Q8_0, gpu.Float16, gpu.Float32}
	for _, dtype := range dtypes {
		b.Run(dtype.String(), func(b *testing.B) {
			decoder, weightBytes := makeSyntheticScaleDecoder(b, llama32_1BScaleConfig, MetalOptions{
				WeightDType:  dtype,
				KVCacheDType: gpu.Float32,
			})
			tokens := makePromptTokens(promptLen, llama32_1BScaleConfig.VocabSize)
			capacity := int64(promptLen + decodeSteps)
			session, err := decoder.NewSession(capacity)
			if err != nil {
				b.Fatal(err)
			}
			b.Cleanup(func() { _ = session.Close() })

			// Warmup.
			row, err := session.Prefill(tokens)
			if err != nil {
				b.Fatal(err)
			}
			nextTok := logitsArgmax(row)
			for range decodeSteps {
				if row, err = session.Decode(nextTok); err != nil {
					b.Fatal(err)
				}
				nextTok = logitsArgmax(row)
			}

			kvBytes := kvCacheBytesForContext(llama32_1BScaleConfig, gpu.Float32, promptLen+decodeSteps/2)
			bytesPerTok := float64(weightBytes + kvBytes)

			b.ReportAllocs()
			var elapsed time.Duration
			b.ResetTimer()
			for b.Loop() {
				b.StopTimer()
				session.Reset()
				row, err = session.Prefill(tokens)
				if err != nil {
					b.Fatal(err)
				}
				nextTok = logitsArgmax(row)
				b.StartTimer()
				start := time.Now()
				for range decodeSteps {
					row, err = session.Decode(nextTok)
					if err != nil {
						b.Fatal(err)
					}
					nextTok = logitsArgmax(row)
				}
				elapsed += time.Since(start)
			}
			b.StopTimer()
			totalToks := float64(decodeSteps * b.N)
			sec := elapsed.Seconds()
			b.ReportMetric(1000*sec/totalToks, "ms/tok")
			b.ReportMetric(totalToks/sec, "tok/s")
			b.ReportMetric((bytesPerTok*totalToks/sec)/1e9, "est-GB/s")
		})
	}
}

// BenchmarkMetalLlama32ScaleGenerateGreedyCached benchmarks end-to-end
// GenerateGreedyCached decode overhead (prompt prefill excluded via warm session
// helper, measuring sustained greedy decode per token and allocations).
func BenchmarkMetalLlama32ScaleGenerateGreedyCached(b *testing.B) {
	const promptLen = 64
	const decodeSteps = 16
	decoder, weightBytes := makeSyntheticScaleDecoder(b, llama32_1BScaleConfig, MetalOptions{
		WeightDType:  gpu.Q4_0,
		KVCacheDType: gpu.Float32,
	})
	tokens := makePromptTokens(promptLen, llama32_1BScaleConfig.VocabSize)
	capacity := int64(promptLen + decodeSteps)
	session, err := decoder.NewSession(capacity)
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = session.Close() })

	// Warmup.
	if _, err = session.Prefill(tokens); err != nil {
		b.Fatal(err)
	}
	var nextTok int64 = 1
	for range decodeSteps {
		if _, err = session.Decode(nextTok); err != nil {
			b.Fatal(err)
		}
	}

	kvBytes := kvCacheBytesForContext(llama32_1BScaleConfig, gpu.Float32, promptLen+decodeSteps/2)
	bytesPerTok := float64(weightBytes + kvBytes)

	b.Run("owned", func(b *testing.B) {
		b.ReportAllocs()
		var elapsed time.Duration
		b.ResetTimer()
		for b.Loop() {
			b.StopTimer()
			session.Reset()
			row, pErr := session.Prefill(tokens)
			if pErr != nil {
				b.Fatal(pErr)
			}
			nextTok, pErr = greedyToken(row)
			if pErr != nil {
				b.Fatal(pErr)
			}
			b.StartTimer()
			start := time.Now()
			for range decodeSteps {
				row, err = session.Decode(nextTok)
				if err != nil {
					b.Fatal(err)
				}
				nextTok, err = greedyToken(row)
				if err != nil {
					b.Fatal(err)
				}
			}
			elapsed += time.Since(start)
		}
		b.StopTimer()
		totalToks := float64(decodeSteps * b.N)
		sec := elapsed.Seconds()
		b.ReportMetric(1000*sec/totalToks, "ms/tok")
		b.ReportMetric(totalToks/sec, "tok/s")
		b.ReportMetric((bytesPerTok*totalToks/sec)/1e9, "est-GB/s")
	})
	b.Run("greedy_reuse", func(b *testing.B) {
		b.ReportAllocs()
		var elapsed time.Duration
		ctx := b.Context()
		b.ResetTimer()
		for b.Loop() {
			b.StopTimer()
			session.Reset()
			var pErr error
			nextTok, pErr = session.runMetalStepGreedy(ctx, tokens, true)
			if pErr != nil {
				b.Fatal(pErr)
			}
			b.StartTimer()
			start := time.Now()
			for range decodeSteps {
				var tok [1]int64
				tok[0] = nextTok
				nextTok, err = session.runMetalStepGreedy(ctx, tok[:], false)
				if err != nil {
					b.Fatal(err)
				}
			}
			elapsed += time.Since(start)
		}
		b.StopTimer()
		totalToks := float64(decodeSteps * b.N)
		sec := elapsed.Seconds()
		b.ReportMetric(1000*sec/totalToks, "ms/tok")
		b.ReportMetric(totalToks/sec, "tok/s")
		b.ReportMetric((bytesPerTok*totalToks/sec)/1e9, "est-GB/s")
	})
}

// BenchmarkMetalLlama32ScaleKVCacheDType compares KVCacheDType Float32 vs Float16
// decode latency and estimated DRAM bandwidth at seq=512, 1024, and 2048.
func BenchmarkMetalLlama32ScaleKVCacheDType(b *testing.B) {
	const decodeSteps = 16
	seqLens := []int{512, 1024, 2000}
	kvDTypes := []gpu.DType{gpu.Float32, gpu.Float16}
	for _, kvDType := range kvDTypes {
		b.Run("kv_"+kvDType.String(), func(b *testing.B) {
			decoder, weightBytes := makeSyntheticScaleDecoder(b, llama32_1BScaleConfig, MetalOptions{
				WeightDType:  gpu.Q4_0,
				KVCacheDType: kvDType,
			})
			for _, seqLen := range seqLens {
				b.Run(fmt.Sprintf("seq%d", seqLen), func(b *testing.B) {
					tokens := makePromptTokens(seqLen, llama32_1BScaleConfig.VocabSize)
					capacity := int64(seqLen + decodeSteps)
					session, err := decoder.NewSession(capacity)
					if err != nil {
						b.Fatal(err)
					}
					b.Cleanup(func() { _ = session.Close() })

					// Prefill once in chunks of 512 to reach seqLen without allocating a huge prefill scratch.
					prefillToSeq := func() int64 {
						session.Reset()
						row, pErr := session.Prefill(tokens[:512])
						if pErr != nil {
							b.Fatal(pErr)
						}
						for pos := 512; pos < seqLen; pos++ {
							if row, pErr = session.Decode(tokens[pos]); pErr != nil {
								b.Fatal(pErr)
							}
						}
						return logitsArgmax(row)
					}

					// Warmup Metal shaders and caches at full seqLen.
					nextTok := prefillToSeq()
					for range decodeSteps {
						row, dErr := session.Decode(nextTok)
						if dErr != nil {
							b.Fatal(dErr)
						}
						nextTok = logitsArgmax(row)
					}

					kvBytes := kvCacheBytesForContext(llama32_1BScaleConfig, kvDType, int64(seqLen+decodeSteps/2))
					bytesPerTok := float64(weightBytes + kvBytes)

					b.ReportAllocs()
					var elapsed time.Duration
					b.ResetTimer()
					for range b.N {
						b.StopTimer()
						nextTok = prefillToSeq()
						b.StartTimer()
						start := time.Now()
						for range decodeSteps {
							row, err := session.Decode(nextTok)
							if err != nil {
								b.Fatal(err)
							}
							nextTok = logitsArgmax(row)
						}
						elapsed += time.Since(start)
					}
					b.StopTimer()
					totalToks := float64(decodeSteps * b.N)
					sec := elapsed.Seconds()
					b.ReportMetric(1000*sec/totalToks, "ms/tok")
					b.ReportMetric(totalToks/sec, "tok/s")
					b.ReportMetric((bytesPerTok*totalToks/sec)/1e9, "est-GB/s")
					b.ReportMetric(float64(kvBytes)/1e6, "kv-MB")
				})
			}
		})
	}
}

func scratchBytesForRows(config Config, rows int64, packed bool) uint64 {
	kvDim := config.KVHeads * (config.Dim / config.Heads)
	perRow := 7*config.Dim + config.FFNDim
	if packed {
		perRow += (config.Dim + 2*kvDim) + 2*config.FFNDim
	} else {
		perRow += config.Dim + 3*kvDim + 2*config.FFNDim
	}
	total := uint64(rows*perRow + config.VocabSize)
	if rows > 1 {
		total += uint64(config.Dim)
	}
	return total * 4
}

// BenchmarkMetalLlama32ScaleChunkedPrefill compares single-pass vs chunked
// prefill scheduling at prompt lengths >= 1024 (p1024, p2048) with chunk sizes
// 256 and 512, reporting ms/op, prefill-tok/s, and approximate scratch MB.
func BenchmarkMetalLlama32ScaleChunkedPrefill(b *testing.B) {
	dtypes := []gpu.DType{gpu.Q4_0, gpu.Q4_1, gpu.Q8_0, gpu.Float16}
	promptLens := []int{1024, 2048}
	chunkSizes := []int{0, 512, 256} // 0 = single-pass
	for _, dtype := range dtypes {
		b.Run(dtype.String(), func(b *testing.B) {
			decoder, _ := makeSyntheticScaleDecoder(b, llama32_1BScaleConfig, MetalOptions{
				WeightDType:  dtype,
				KVCacheDType: gpu.Float32,
			})
			packed, unpacked := decoder.metalScratchLayout()
			for _, promptLen := range promptLens {
				tokens := makePromptTokens(promptLen, llama32_1BScaleConfig.VocabSize)
				for _, chunkSize := range chunkSizes {
					name := fmt.Sprintf("p%d/single", promptLen)
					effectiveChunk := promptLen
					if chunkSize > 0 {
						name = fmt.Sprintf("p%d/chunk%d", promptLen, chunkSize)
						effectiveChunk = chunkSize
					}
					b.Run(name, func(b *testing.B) {
						session, err := decoder.NewSession(int64(promptLen))
						if err != nil {
							b.Fatal(err)
						}
						b.Cleanup(func() { _ = session.Close() })

						runOnce := func() error {
							session.Reset()
							state := session.metal
							decoder.metal.mu.RLock()
							defer decoder.metal.mu.RUnlock()
							state.mu.Lock()
							defer state.mu.Unlock()
							finalStart := 0
							if chunkSize > 0 {
								var cErr error
								if finalStart, cErr = session.runMetalPrefillChunksLocked(b.Context(), tokens, effectiveChunk, packed, unpacked); cErr != nil {
									return cErr
								}
							}
							tail := tokens[finalStart:]
							scratch, sErr := state.acquireScratch(decoder.metal.device, decoder.config, int64(len(tail)), 1, packed, unpacked)
							if sErr != nil {
								return sErr
							}
							if cap(state.updates) < len(state.caches) {
								state.updates = make([]*gpu.KVAppend, len(state.caches))
							}
							updates := state.updates[:len(state.caches)]
							clear(updates)
							dst := state.ensureLogitsBuf(decoder.config.VocabSize)
							if _, sErr = decoder.metalLogitsInto(b.Context(), tail, int64(finalStart), state.caches, updates, scratch, true, dst); sErr != nil {
								discardMetalAppends(updates)
								clear(updates)
								return sErr
							}
							for _, u := range updates {
								if sErr = u.Publish(); sErr != nil {
									discardMetalAppends(updates)
									clear(updates)
									return sErr
								}
							}
							discardMetalAppends(updates)
							clear(updates)
							state.position = int64(len(tokens))
							return nil
						}

						if err = runOnce(); err != nil {
							b.Fatal(err)
						}

						scratchMB := float64(scratchBytesForRows(llama32_1BScaleConfig, int64(effectiveChunk), packed)) / 1e6
						b.ReportAllocs()
						var elapsed time.Duration
						b.ResetTimer()
						for b.Loop() {
							start := time.Now()
							if err = runOnce(); err != nil {
								b.Fatal(err)
							}
							elapsed += time.Since(start)
						}
						b.StopTimer()
						sec := elapsed.Seconds()
						b.ReportMetric(1000*sec/float64(b.N), "ms/op")
						b.ReportMetric(float64(promptLen*b.N)/sec, "prefill-tok/s")
						b.ReportMetric(scratchMB, "scratch-MB")
					})
				}
			}
		})
	}
}
