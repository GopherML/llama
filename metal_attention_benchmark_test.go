//go:build darwin && arm64 && cgo && metal && !purego

package llama

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/GopherML/neuralnetwork/gpu"
)

func loadSyntheticMetalDecoder(b *testing.B) *Decoder {
	b.Helper()
	var data, err = os.ReadFile(filepath.Join("testdata", "tiny_gqa.model.json"))
	if err != nil {
		b.Fatal(err)
	}
	var fixture modelFixture
	if err = json.Unmarshal(data, &fixture); err != nil {
		b.Fatal(err)
	}
	var device *gpu.Device
	if device, err = gpu.OpenDefault(); err != nil {
		if errors.Is(err, gpu.ErrUnavailable) {
			b.Skip(err)
		}
		b.Fatal(err)
	}
	var model = &metalModel{device: device, attention: true}
	b.Cleanup(func() {
		if closeErr := model.close(); closeErr != nil {
			b.Error(closeErr)
		}
	})
	var config = fixture.Config
	var decoder = &Decoder{config: config, blocks: make([]blockWeights, config.Layers), metal: model}
	if err = decoder.loadWeights(b.Context(), fixture.Weights, func(_ int, weight decoderWeight) (string, []float32, error) {
		return weight.name, weight.values, nil
	}); err != nil {
		b.Fatal(err)
	}
	if err = model.loadRotary(b.Context(), config); err != nil {
		b.Fatal(err)
	}
	return decoder
}

// BenchmarkMetalAttentionSyntheticPrefillDecode exercises repeated multi-turn
// Reset -> Prefill -> Decode cycles without requiring external Llama weights.
func BenchmarkMetalAttentionSyntheticPrefillDecode(b *testing.B) {
	var decoder = loadSyntheticMetalDecoder(b)
	const promptLen = 4
	const decodeSteps = 4
	var prompt = make([]int64, promptLen)
	for i := range prompt {
		prompt[i] = int64(i % int(decoder.config.VocabSize))
	}
	var session, err = decoder.NewSession(promptLen + decodeSteps)
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { _ = session.Close() })

	// Warm up both prefill and decode paths.
	var logits []float32
	if logits, err = session.Prefill(prompt); err != nil {
		b.Fatal(err)
	}
	for range decodeSteps {
		if logits, err = session.Decode(logitsArgmax(logits)); err != nil {
			b.Fatal(err)
		}
	}

	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		session.Reset()
		if logits, err = session.Prefill(prompt); err != nil {
			b.Fatal(err)
		}
		for range decodeSteps {
			if logits, err = session.Decode(logitsArgmax(logits)); err != nil {
				b.Fatal(err)
			}
		}
	}
}

func logitsArgmax(values []float32) int64 {
	var best int
	for i := 1; i < len(values); i++ {
		if values[i] > values[best] {
			best = i
		}
	}
	return int64(best)
}
