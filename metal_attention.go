package llama

import (
	"context"
	"errors"
	"fmt"

	"github.com/GopherML/neuralnetwork/gpu"
	"github.com/GopherML/neuralnetwork/tensor"
)

type metalAttentionWeights struct {
	attentionNorm, q, k, v, qkv, o, ffnNorm *gpu.Tensor
}

func newMetalAttentionScratch(device *gpu.Device, config Config, rows, logitRows int64, packed, unpacked bool) (out *metalAttentionScratch, err error) {
	var (
		scratch metalAttentionScratch
		hidden  = []int64{rows, config.Dim}
		kvDim   = config.KVHeads * (config.Dim / config.Heads)
		kv      = []int64{rows, kvDim}
		wide    = []int64{rows, config.FFNDim}
	)
	for _, item := range [...]struct {
		dst   **gpu.Tensor
		shape []int64
	}{
		{&scratch.hidden, hidden},
		{&scratch.normalized, hidden},
		{&scratch.rotatedQ, hidden},
		{&scratch.attended, hidden},
		{&scratch.projected, hidden},
		{&scratch.ffn.activated, wide},
		{&scratch.ffn.output, hidden},
		{&scratch.logits, []int64{logitRows, config.VocabSize}},
	} {
		if *item.dst, err = device.NewFloat32(item.shape); err != nil {
			scratch.close()
			return nil, err
		}
	}
	if logitRows == 1 {
		if scratch.argMax, err = device.NewInt32([]int64{1}); err != nil {
			scratch.close()
			return nil, err
		}
	}
	if unpacked {
		for _, item := range [...]struct {
			dst   **gpu.Tensor
			shape []int64
		}{
			{&scratch.q, hidden},
			{&scratch.k, kv},
			{&scratch.v, kv},
			{&scratch.rotatedK, kv},
			{&scratch.ffn.gate, wide},
			{&scratch.ffn.up, wide},
		} {
			if *item.dst, err = device.NewFloat32(item.shape); err != nil {
				scratch.close()
				return nil, err
			}
		}
	}
	if packed {
		if scratch.qkv, err = device.NewFloat32([]int64{rows, config.Dim + 2*kvDim}); err != nil {
			scratch.close()
			return nil, err
		}
		if scratch.ffn.gateUp, err = device.NewFloat32([]int64{rows, 2 * config.FFNDim}); err != nil {
			scratch.close()
			return nil, err
		}
	}
	if logitRows != rows {
		if scratch.last, err = device.NewFloat32([]int64{1, config.Dim}); err != nil {
			scratch.close()
			return nil, err
		}
	}
	return &scratch, nil
}

// The command orders all reads before later layers overwrite the same scratch.
// The per-layer KV slots survive that reuse, with separate slots per session.
type metalAttentionScratch struct {
	hidden, normalized               *gpu.Tensor
	q, k, v, qkv, rotatedQ, rotatedK *gpu.Tensor
	attended, projected              *gpu.Tensor
	last, logits, argMax             *gpu.Tensor
	ffn                              metalFFNActivations
}

func (s *metalAttentionScratch) close() {
	for _, value := range [...]*gpu.Tensor{
		s.hidden, s.normalized, s.q, s.k, s.v, s.qkv, s.rotatedQ, s.rotatedK,
		s.attended, s.projected, s.ffn.gate, s.ffn.up, s.ffn.gateUp, s.ffn.activated, s.ffn.output,
		s.last, s.logits, s.argMax,
	} {
		_ = value.Close()
	}
}

func (d *Decoder) forwardMetalPrefix(ctx context.Context, tokens []int64) (out *tensor.Tensor, err error) {
	var m = d.metal
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.closed {
		return nil, fmt.Errorf("llama: Metal attention: %w", gpu.ErrClosed)
	}
	if err = ctx.Err(); err != nil {
		return nil, err
	}

	var caches []*gpu.KVCache
	if caches, err = newMetalCaches(m.device, d.config, int64(len(tokens)), m.effectiveKVCacheDType()); err != nil {
		return nil, err
	}
	defer closeMetalCaches(caches)
	var updates = make([]*gpu.KVAppend, len(caches))
	defer discardMetalAppends(updates)
	var values []float32
	if values, err = d.metalLogits(ctx, tokens, 0, caches, updates, nil, false); err != nil {
		return nil, err
	}
	if out, err = tensor.FromFloat32([]int64{int64(len(tokens)), d.config.VocabSize}, values); err != nil {
		return nil, err
	}
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

// metalLogits is shared by full-prefix inference, prefill and decode. The caller
// owns the model read lock, private caches and cleanup of each staged append.
// When scratch is nil, a temporary scratch is allocated and closed per call.
func (d *Decoder) metalLogits(ctx context.Context, tokens []int64, position int64, caches []*gpu.KVCache, updates []*gpu.KVAppend, scratch *metalAttentionScratch, lastOnly bool) (out []float32, err error) {
	return d.metalLogitsInto(ctx, tokens, position, caches, updates, scratch, lastOnly, nil)
}

func (d *Decoder) metalScratchLayout() (packed, unpacked bool) {
	if len(d.blocks) == 0 {
		packed = d.metal.packQuantized()
		return packed, !packed
	}
	for _, block := range d.blocks {
		if block.metalAttention.qkv != nil || block.metal.gateUp != nil {
			packed = true
		}
		if block.metalAttention.qkv == nil || block.metal.gateUp == nil {
			unpacked = true
		}
	}
	return packed, unpacked
}

// metalLogitsInto is metalLogits downloading into dst when len(dst) matches the
// logit element count, avoiding a per-step host allocation.
func (d *Decoder) metalLogitsInto(ctx context.Context, tokens []int64, position int64, caches []*gpu.KVCache, updates []*gpu.KVAppend, scratch *metalAttentionScratch, lastOnly bool, dst []float32) (out []float32, err error) {
	if err = ctx.Err(); err != nil {
		return nil, err
	}
	var (
		rows      = int64(len(tokens))
		logitRows = rows
	)
	if lastOnly {
		logitRows = 1
	}
	if scratch == nil {
		var packed, unpacked = d.metalScratchLayout()
		if scratch, err = newMetalAttentionScratch(d.metal.device, d.config, rows, logitRows, packed, unpacked); err != nil {
			return nil, fmt.Errorf("llama: allocate Metal attention scratch: %w", err)
		}
		defer scratch.close()
	}

	if err = d.runMetalScope(ctx, scratch, tokens, position, caches, updates); err != nil {
		return nil, err
	}

	// The successful device allocation checked the byte count before this
	// host allocation. Session callers own this slice and can validate it in place.
	want := int(logitRows * d.config.VocabSize)
	if len(dst) == want {
		out = dst
	} else {
		out = make([]float32, want)
	}
	if err = scratch.logits.DownloadInto(out); err != nil {
		return nil, fmt.Errorf("llama: download Metal logits: %w", err)
	}
	return out, nil
}

func (d *Decoder) runMetalScope(ctx context.Context, scratch *metalAttentionScratch, tokens []int64, position int64, caches []*gpu.KVCache, updates []*gpu.KVAppend) (err error) {
	return d.runMetalScopeLogits(ctx, scratch, tokens, position, caches, updates, true, false)
}

func (d *Decoder) runMetalScopeLogits(ctx context.Context, scratch *metalAttentionScratch, tokens []int64, position int64, caches []*gpu.KVCache, updates []*gpu.KVAppend, emitLogits, emitArgMax bool) (err error) {
	var scope *gpu.Scope
	if scope, err = d.metal.device.NewScope(); err != nil {
		return err
	}
	defer func() {
		// Finish an outstanding command before the caller discards its appends
		// or releases scratch. A canceled Wait leaves those appends unpublished.
		if closeErr := scope.Close(); closeErr != nil {
			err = errors.Join(err, closeErr)
		}
	}()
	if err = scope.GatherRows(d.metalEmbedding, tokens, scratch.hidden); err != nil {
		return fmt.Errorf("llama: Metal embedding: %w", err)
	}
	if len(d.blocks) > 0 {
		// Layer 0 pre-attention norm has no prior residual add.
		if err = scope.RMSNorm(scratch.hidden, d.blocks[0].metalAttention.attentionNorm, scratch.normalized, d.config.NormEpsilon); err != nil {
			return fmt.Errorf("llama: layer 0: %w", err)
		}
		for index, block := range d.blocks {
			if err = ctx.Err(); err != nil {
				return err
			}
			var nextNorm *gpu.Tensor
			switch {
			case index+1 < len(d.blocks):
				nextNorm = d.blocks[index+1].metalAttention.attentionNorm
			case emitLogits:
				nextNorm = d.metalNorm
			}
			if updates[index], err = d.encodeMetalBlock(scope, scratch, block, caches[index], position, nextNorm); err != nil {
				return fmt.Errorf("llama: layer %d: %w", index, err)
			}
		}
	} else if emitLogits {
		if err = scope.RMSNorm(scratch.hidden, d.metalNorm, scratch.normalized, d.config.NormEpsilon); err != nil {
			return fmt.Errorf("llama: final norm: %w", err)
		}
	}
	if emitLogits {
		var hidden = scratch.normalized
		if scratch.last != nil {
			if err = scope.SliceAxis(hidden, scratch.last, 0, len(tokens)-1, 1); err != nil {
				return fmt.Errorf("llama: final prompt row: %w", err)
			}
			hidden = scratch.last
		}
		if err = scope.MatMulRightTranspose(hidden, d.metalOutput, scratch.logits); err != nil {
			return fmt.Errorf("llama: Metal classifier: %w", err)
		}
		if emitArgMax {
			if err = scope.ArgMax(scratch.logits, scratch.argMax); err != nil {
				return fmt.Errorf("llama: Metal argmax: %w", err)
			}
		}
	}
	if err = scope.Submit(ctx); err != nil {
		return err
	}
	return scope.Wait(ctx)
}

func (d *Decoder) encodeMetalBlock(scope *gpu.Scope, s *metalAttentionScratch, block blockWeights, cache *gpu.KVCache, position int64, nextNorm *gpu.Tensor) (update *gpu.KVAppend, err error) {
	var (
		w         = block.metalAttention
		m         = d.metal
		epsilon   = d.config.NormEpsilon
		headWidth = d.config.Dim / d.config.Heads
	)
	if w.qkv != nil {
		if err = scope.MatMulRightTranspose(s.normalized, w.qkv, s.qkv); err != nil {
			return nil, err
		}
		if update, err = scope.QKVRoPEAppendKV(s.qkv, m.cosine, m.sine, s.rotatedQ, cache, d.config.Heads, d.config.KVHeads, headWidth, position, 0); err != nil {
			return nil, err
		}
	} else {
		if err = scope.MatMulRightTranspose(s.normalized, w.q, s.q); err != nil {
			return nil, err
		}
		if err = scope.MatMulRightTranspose(s.normalized, w.k, s.k); err != nil {
			return nil, err
		}
		if err = scope.MatMulRightTranspose(s.normalized, w.v, s.v); err != nil {
			return nil, err
		}
		if err = scope.RotatePairs(s.q, m.cosine, m.sine, s.rotatedQ, headWidth, position, 0); err != nil {
			return nil, err
		}
		if err = scope.RotatePairs(s.k, m.cosine, m.sine, s.rotatedK, headWidth, position, 0); err != nil {
			return nil, err
		}
		if update, err = scope.AppendKV(cache, s.rotatedK, s.v, position); err != nil {
			return nil, err
		}
	}
	if err = scope.CausalAttention(s.rotatedQ, cache, s.attended, position); err != nil {
		return update, err
	}
	if err = scope.MatMulRightTranspose(s.attended, w.o, s.projected); err != nil {
		return update, err
	}
	// Fuse post-attention residual add with this layer's FFN RMSNorm, updating
	// s.hidden in place as the residual for the FFN branch.
	if err = scope.AddRMSNorm(s.hidden, s.normalized, s.hidden, s.projected, w.ffnNorm, epsilon); err != nil {
		return update, err
	}
	if err = s.ffn.encode(scope, s.normalized, block.metal); err != nil {
		return update, err
	}
	if nextNorm == nil {
		return update, nil
	}
	// Fuse post-FFN residual add with the next layer's pre-attention RMSNorm
	// (or the final output RMSNorm for the last layer).
	return update, scope.AddRMSNorm(s.hidden, s.normalized, s.hidden, s.ffn.output, nextNorm, epsilon)
}

func discardMetalAppends(updates []*gpu.KVAppend) {
	for _, update := range updates {
		_ = update.Close()
	}
}
