package llama

import (
	"context"
	"fmt"
	"sync"

	"github.com/GopherML/neuralnetwork/gpu"
	"github.com/GopherML/neuralnetwork/tensor"
)

func (m *metalModel) newSession(config Config, capacity int64) (out *metalSession, err error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.closed {
		return nil, fmt.Errorf("llama: Metal attention: %w", gpu.ErrClosed)
	}
	var caches []*gpu.KVCache
	if caches, err = newMetalCaches(m.device, config, capacity, m.effectiveKVCacheDType()); err != nil {
		return nil, err
	}
	var state = &metalSession{caches: caches}
	m.sessionsMu.Lock()
	defer m.sessionsMu.Unlock()
	if m.sessions == nil {
		m.sessions = make(map[*metalSession]struct{})
	}
	m.sessions[state] = struct{}{}
	return state, nil
}

func newMetalCaches(device *gpu.Device, config Config, capacity int64, dtype gpu.DType) (out []*gpu.KVCache, err error) {
	var width = config.Dim / config.Heads
	if _, _, err = tensor.ValidateShape([]int64{4, config.Layers, capacity, config.KVHeads, width}, tensor.Float32); err != nil {
		return nil, fmt.Errorf("llama: Metal session KV storage: %w", err)
	}
	if dtype == 0 {
		dtype = gpu.Float32
	}
	var caches = make([]*gpu.KVCache, config.Layers)
	for layer := range caches {
		if dtype == gpu.Float32 {
			caches[layer], err = gpu.NewKVCache(device, capacity, config.KVHeads, width)
		} else {
			caches[layer], err = gpu.NewKVCacheWithDType(device, capacity, config.KVHeads, width, dtype)
		}
		if err != nil {
			closeMetalCaches(caches)
			return nil, fmt.Errorf("llama: allocate Metal KV cache for layer %d: %w", layer, err)
		}
	}
	return caches, nil
}

func closeMetalCaches(caches []*gpu.KVCache) {
	for _, cache := range caches {
		_ = cache.Close()
	}
}

// metalSession serializes steps, position reads, resets and cleanup. It is
// shared by any copies of the Session handle. A nil cache slice means closed.
// decodeScratch (rows=1, logitRows=1) is cached separately from prefillScratch
// (rows>1, logitRows=1) so prompt-to-decode and multi-turn reset transitions
// avoid tearing down and reallocating Metal scratch buffers.
type metalSession struct {
	mu               sync.Mutex
	position         int64
	caches           []*gpu.KVCache
	decodeScratch    *metalAttentionScratch
	prefillScratch   *metalAttentionScratch
	prefillRows      int64
	prefillLogitRows int64
	updates          []*gpu.KVAppend
}

func (s *metalSession) acquireScratch(device *gpu.Device, config Config, rows, logitRows int64, packed, unpacked bool) (*metalAttentionScratch, error) {
	if rows == 1 && logitRows == 1 {
		if s.decodeScratch != nil {
			return s.decodeScratch, nil
		}
		scratch, err := newMetalAttentionScratch(device, config, 1, 1, packed, unpacked)
		if err != nil {
			return nil, err
		}
		s.decodeScratch = scratch
		return s.decodeScratch, nil
	}
	if s.prefillScratch != nil && s.prefillRows == rows && s.prefillLogitRows == logitRows {
		return s.prefillScratch, nil
	}
	s.closePrefillScratch()
	scratch, err := newMetalAttentionScratch(device, config, rows, logitRows, packed, unpacked)
	if err != nil {
		return nil, err
	}
	s.prefillScratch = scratch
	s.prefillRows = rows
	s.prefillLogitRows = logitRows
	return s.prefillScratch, nil
}

func (s *metalSession) closePrefillScratch() {
	if s.prefillScratch != nil {
		s.prefillScratch.close()
		s.prefillScratch = nil
	}
	s.prefillRows = 0
	s.prefillLogitRows = 0
}

func (s *metalSession) closeScratch() {
	if s.decodeScratch != nil {
		s.decodeScratch.close()
		s.decodeScratch = nil
	}
	s.closePrefillScratch()
}

func (s *metalSession) close() {
	s.mu.Lock()
	defer s.mu.Unlock()
	closeMetalCaches(s.caches)
	s.caches = nil
	s.closeScratch()
}

func (s *metalSession) reset() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.caches == nil {
		return
	}
	for _, cache := range s.caches {
		// Step and close exclusion makes each private cache idle and open.
		_ = cache.Reset()
	}
	s.position = 0
}

func (s *Session) runMetalStep(ctx context.Context, tokens []int64, prefill bool) (out []float32, err error) {
	return s.runMetalStepInto(ctx, tokens, prefill, nil)
}

func (s *Session) runMetalPrefillChunksLocked(ctx context.Context, tokens []int64, maxChunk int, packed, unpacked bool) (finalStart int, err error) {
	var d, state = s.decoder, s.metal
	if cap(state.updates) < len(state.caches) {
		state.updates = make([]*gpu.KVAppend, len(state.caches))
	} else {
		state.updates = state.updates[:len(state.caches)]
	}
	var updates = state.updates
	for start := 0; ; {
		end := prefillChunkEnd(start, len(tokens), maxChunk)
		if end == len(tokens) {
			return start, nil
		}
		chunk := tokens[start:end]
		scratch, sErr := state.acquireScratch(d.metal.device, d.config, int64(len(chunk)), 1, packed, unpacked)
		if sErr != nil {
			return 0, fmt.Errorf("llama: allocate Metal attention scratch: %w", sErr)
		}
		clear(updates)
		if err = d.runMetalScopeLogits(ctx, scratch, chunk, int64(start), state.caches, updates, false, false); err != nil {
			discardMetalAppends(updates)
			clear(updates)
			state.closeScratch()
			return 0, err
		}
		for layer, update := range updates {
			if err = update.Publish(); err != nil {
				discardMetalAppends(updates)
				clear(updates)
				return 0, fmt.Errorf("llama: publish Metal KV cache for layer %d: %w", layer, err)
			}
		}
		discardMetalAppends(updates)
		clear(updates)
		start = end
	}
}

func (s *Session) runMetalStepInto(ctx context.Context, tokens []int64, prefill bool, dst []float32) (out []float32, err error) {
	var d, state = s.decoder, s.metal
	d.metal.mu.RLock()
	defer d.metal.mu.RUnlock()
	state.mu.Lock()
	defer state.mu.Unlock()
	if state.caches == nil {
		return nil, fmt.Errorf("llama: Metal session: %w", gpu.ErrClosed)
	}
	if prefill {
		err = s.validatePrefill(tokens, state.position)
	} else {
		err = s.validateDecode(tokens[0], state.position)
	}
	if err != nil {
		return nil, err
	}
	if err = ctx.Err(); err != nil {
		return nil, err
	}

	var (
		packed, unpacked = d.metalScratchLayout()
		pos              = state.position
		stepTokens       = tokens
	)
	if prefill && len(tokens) > defaultMetalPrefillChunkSize {
		var finalStart int
		if finalStart, err = s.runMetalPrefillChunksLocked(ctx, tokens, defaultMetalPrefillChunkSize, packed, unpacked); err != nil {
			return nil, err
		}
		pos = int64(finalStart)
		stepTokens = tokens[finalStart:]
	}
	var (
		rows    = int64(len(stepTokens))
		scratch *metalAttentionScratch
	)
	if scratch, err = state.acquireScratch(d.metal.device, d.config, rows, 1, packed, unpacked); err != nil {
		return nil, fmt.Errorf("llama: allocate Metal attention scratch: %w", err)
	}
	if cap(state.updates) < len(state.caches) {
		state.updates = make([]*gpu.KVAppend, len(state.caches))
	} else {
		state.updates = state.updates[:len(state.caches)]
		clear(state.updates)
	}
	var updates = state.updates
	defer func() {
		discardMetalAppends(updates)
		clear(updates)
	}()
	if out, err = d.metalLogitsInto(ctx, stepTokens, pos, state.caches, updates, scratch, true, dst); err != nil {
		state.closeScratch()
		return nil, err
	}
	var next = pos + rows
	if err = validateSessionLogits(ctx, out, next); err != nil {
		state.closeScratch()
		return nil, err
	}

	// A successful Wait made every append publishable. Both locks exclude
	// close, reset and concurrent steps through publication and cursor update.
	for layer, update := range updates {
		if err = update.Publish(); err != nil {
			return nil, fmt.Errorf("llama: publish Metal KV cache for layer %d: %w", layer, err)
		}
	}
	state.position = next
	return out, nil
}

// runMetalStepGreedy runs a Metal prefill or decode step with in-scope GPU
// ArgMax, downloading only the 4-byte winning token ID.
func (s *Session) runMetalStepGreedy(ctx context.Context, tokens []int64, prefill bool) (nextID int64, err error) {
	var d, state = s.decoder, s.metal
	d.metal.mu.RLock()
	defer d.metal.mu.RUnlock()
	state.mu.Lock()
	defer state.mu.Unlock()
	if state.caches == nil {
		return 0, fmt.Errorf("llama: Metal session: %w", gpu.ErrClosed)
	}
	if prefill {
		err = s.validatePrefill(tokens, state.position)
	} else {
		err = s.validateDecode(tokens[0], state.position)
	}
	if err != nil {
		return 0, err
	}
	if err = ctx.Err(); err != nil {
		return 0, err
	}

	var (
		packed, unpacked = d.metalScratchLayout()
		pos              = state.position
		stepTokens       = tokens
	)
	if prefill && len(tokens) > defaultMetalPrefillChunkSize {
		var finalStart int
		if finalStart, err = s.runMetalPrefillChunksLocked(ctx, tokens, defaultMetalPrefillChunkSize, packed, unpacked); err != nil {
			return 0, err
		}
		pos = int64(finalStart)
		stepTokens = tokens[finalStart:]
	}
	var (
		rows    = int64(len(stepTokens))
		scratch *metalAttentionScratch
	)
	if scratch, err = state.acquireScratch(d.metal.device, d.config, rows, 1, packed, unpacked); err != nil {
		return 0, fmt.Errorf("llama: allocate Metal attention scratch: %w", err)
	}
	if cap(state.updates) < len(state.caches) {
		state.updates = make([]*gpu.KVAppend, len(state.caches))
	} else {
		state.updates = state.updates[:len(state.caches)]
		clear(state.updates)
	}
	var updates = state.updates
	defer func() {
		discardMetalAppends(updates)
		clear(updates)
	}()
	if err = d.runMetalScopeLogits(ctx, scratch, stepTokens, pos, state.caches, updates, true, true); err != nil {
		state.closeScratch()
		return 0, err
	}
	var tokenBuf [1]int32
	if err = scratch.argMax.DownloadInt32Into(tokenBuf[:]); err != nil {
		state.closeScratch()
		return 0, fmt.Errorf("llama: download Metal argmax: %w", err)
	}
	if err = ctx.Err(); err != nil {
		state.closeScratch()
		return 0, err
	}
	nextID = int64(tokenBuf[0])
	if nextID < 0 || nextID >= d.config.VocabSize {
		state.closeScratch()
		return 0, fmt.Errorf("llama: Metal argmax returned out-of-range token ID %d for vocab size %d", nextID, d.config.VocabSize)
	}
	var next = pos + rows

	for layer, update := range updates {
		if err = update.Publish(); err != nil {
			return 0, fmt.Errorf("llama: publish Metal KV cache for layer %d: %w", layer, err)
		}
	}
	state.position = next
	return nextID, nil
}
