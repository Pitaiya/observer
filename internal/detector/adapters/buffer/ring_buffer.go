package buffer

import (
	"fmt"

	"github.com/Pitaiya/observer/internal/detector/domain"
)

// RingBuffer is a fixed-capacity circular buffer of validated domain.Sample
// values for a single service.
type RingBuffer struct {
	buf   []domain.Sample
	head  int
	count int
}

// NewRingBuffer creates a RingBuffer with the given positive capacity.
func NewRingBuffer(capacity int) (*RingBuffer, error) {
	if capacity <= 0 {
		return nil, fmt.Errorf("%w: ring buffer capacity must be > 0", domain.ErrInvalidConfig)
	}
	return &RingBuffer{
		buf: make([]domain.Sample, capacity),
	}, nil
}

// Push validates sample and appends it to the buffer, overwriting the oldest
// sample when full. Invalid samples return an error without modifying state.
func (rb *RingBuffer) Push(sample domain.Sample) error {
	if err := sample.Validate(); err != nil {
		return err
	}
	rb.pushValidated(sample)
	return nil
}

func (rb *RingBuffer) pushValidated(sample domain.Sample) {
	rb.buf[rb.head] = sample
	rb.head = (rb.head + 1) % len(rb.buf)
	if rb.count < len(rb.buf) {
		rb.count++
	}
}

// Len returns the number of samples currently stored in the buffer.
func (rb *RingBuffer) Len() int {
	return rb.count
}

// Cap returns the fixed capacity of the buffer.
func (rb *RingBuffer) Cap() int {
	return len(rb.buf)
}

func (rb *RingBuffer) startIndex() int {
	if rb.count < len(rb.buf) {
		return 0
	}
	return rb.head
}

// Snapshot returns a newly allocated slice of stored samples in chronological
// order from oldest to newest.
func (rb *RingBuffer) Snapshot() []domain.Sample {
	if rb.count == 0 {
		return nil
	}
	out := make([]domain.Sample, rb.count)
	start := rb.startIndex()
	n := len(rb.buf)
	for i := range rb.count {
		out[i] = rb.buf[(start+i)%n]
	}
	return out
}

// FeatureSnapshot returns a newly allocated slice of feature vectors for stored
// samples in chronological order from oldest to newest.
func (rb *RingBuffer) FeatureSnapshot() [][domain.NumFeatures]float64 {
	if rb.count == 0 {
		return nil
	}
	out := make([][domain.NumFeatures]float64, rb.count)
	start := rb.startIndex()
	n := len(rb.buf)
	for i := range rb.count {
		out[i] = rb.buf[(start+i)%n].Features()
	}
	return out
}
