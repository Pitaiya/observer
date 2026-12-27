package detector

import (
	"encoding/binary"
	"errors"
	"math"
	"reflect"
	"sync"
	"testing"
	"time"
)

func makeSample(serviceID string, seq int) Sample {
	return Sample{
		ServiceID:   serviceID,
		Timestamp:   time.Date(2026, 12, 27, 12, 0, seq, 0, time.UTC),
		LatencyMS:   float64(10 + seq),
		ErrorRate:   0.01 * float64(seq%10),
		RequestRate: float64(100 + seq*5),
		PodHealth:   1.0 - 0.05*float64(seq%5),
	}
}

func TestNewRingBufferInvalidCapacity(t *testing.T) {
	for _, capVal := range []int{0, -1, -5} {
		rb, err := NewRingBuffer(capVal)
		if !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("NewRingBuffer(%d) err = %v, want ErrInvalidConfig", capVal, err)
		}
		if rb != nil {
			t.Errorf("NewRingBuffer(%d) returned non-nil buffer", capVal)
		}
	}
}

func TestNewServiceBuffersInvalidCapacity(t *testing.T) {
	for _, capVal := range []int{0, -1, -5} {
		sb, err := NewServiceBuffers(capVal)
		if !errors.Is(err, ErrInvalidConfig) {
			t.Errorf("NewServiceBuffers(%d) err = %v, want ErrInvalidConfig", capVal, err)
		}
		if sb != nil {
			t.Errorf("NewServiceBuffers(%d) returned non-nil ServiceBuffers", capVal)
		}
	}
}

func TestRingBufferFillAndWrapAround(t *testing.T) {
	rb, err := NewRingBuffer(3)
	if err != nil {
		t.Fatalf("NewRingBuffer(3) unexpected error: %v", err)
	}
	if rb.Cap() != 3 || rb.Len() != 0 {
		t.Fatalf("initial Cap=%d Len=%d, want 3 and 0", rb.Cap(), rb.Len())
	}
	if got := rb.Snapshot(); len(got) != 0 {
		t.Fatalf("empty Snapshot() = %v, want empty", got)
	}
	if got := rb.FeatureSnapshot(); len(got) != 0 {
		t.Fatalf("empty FeatureSnapshot() = %v, want empty", got)
	}

	s1 := makeSample("svc", 1)
	s2 := makeSample("svc", 2)
	s3 := makeSample("svc", 3)
	s4 := makeSample("svc", 4)
	s5 := makeSample("svc", 5)

	// Partial fill (2 of 3).
	for _, s := range []Sample{s1, s2} {
		if err := rb.Push(s); err != nil {
			t.Fatalf("Push failed: %v", err)
		}
	}
	if rb.Len() != 2 {
		t.Fatalf("Len() = %d, want 2", rb.Len())
	}
	if got, want := rb.Snapshot(), []Sample{s1, s2}; !reflect.DeepEqual(got, want) {
		t.Fatalf("partial Snapshot() = %v, want %v", got, want)
	}

	// Exact fill (3 of 3).
	if err := rb.Push(s3); err != nil {
		t.Fatalf("Push s3 failed: %v", err)
	}
	if rb.Len() != 3 {
		t.Fatalf("Len() = %d, want 3", rb.Len())
	}
	if got, want := rb.Snapshot(), []Sample{s1, s2, s3}; !reflect.DeepEqual(got, want) {
		t.Fatalf("exact Snapshot() = %v, want %v", got, want)
	}

	// Wrap-around overwrite.
	if err := rb.Push(s4); err != nil {
		t.Fatalf("Push s4 failed: %v", err)
	}
	if err := rb.Push(s5); err != nil {
		t.Fatalf("Push s5 failed: %v", err)
	}
	if rb.Len() != 3 || rb.Cap() != 3 {
		t.Fatalf("after wrap Len=%d Cap=%d, want 3 and 3", rb.Len(), rb.Cap())
	}

	wantSamples := []Sample{s3, s4, s5}
	if got := rb.Snapshot(); !reflect.DeepEqual(got, wantSamples) {
		t.Fatalf("wrap Snapshot() = %v, want %v", got, wantSamples)
	}

	wantFeatures := [][NumFeatures]float64{s3.Features(), s4.Features(), s5.Features()}
	if got := rb.FeatureSnapshot(); !reflect.DeepEqual(got, wantFeatures) {
		t.Fatalf("wrap FeatureSnapshot() = %v, want %v", got, wantFeatures)
	}
}

func TestRingBufferCapacityOne(t *testing.T) {
	rb, err := NewRingBuffer(1)
	if err != nil {
		t.Fatalf("NewRingBuffer(1) failed: %v", err)
	}
	s1 := makeSample("svc", 1)
	s2 := makeSample("svc", 2)
	if err := rb.Push(s1); err != nil {
		t.Fatalf("Push s1 failed: %v", err)
	}
	if err := rb.Push(s2); err != nil {
		t.Fatalf("Push s2 failed: %v", err)
	}
	if rb.Len() != 1 {
		t.Fatalf("Len() = %d, want 1", rb.Len())
	}
	if got, want := rb.Snapshot(), []Sample{s2}; !reflect.DeepEqual(got, want) {
		t.Fatalf("Snapshot() = %v, want %v", got, want)
	}
}

func TestRingBufferRejectsInvalidSampleWithoutMutation(t *testing.T) {
	rb, err := NewRingBuffer(3)
	if err != nil {
		t.Fatalf("NewRingBuffer(3) failed: %v", err)
	}
	s1 := makeSample("svc", 1)
	s2 := makeSample("svc", 2)
	if err := rb.Push(s1); err != nil {
		t.Fatalf("Push s1 failed: %v", err)
	}
	if err := rb.Push(s2); err != nil {
		t.Fatalf("Push s2 failed: %v", err)
	}

	invalidSamples := []struct {
		name   string
		mutate func(*Sample)
	}{
		{"empty service id", func(s *Sample) { s.ServiceID = "" }},
		{"whitespace service id", func(s *Sample) { s.ServiceID = "   " }},
		{"NaN latency", func(s *Sample) { s.LatencyMS = math.NaN() }},
		{"+Inf error rate", func(s *Sample) { s.ErrorRate = math.Inf(1) }},
		{"-Inf request rate", func(s *Sample) { s.RequestRate = math.Inf(-1) }},
		{"negative latency", func(s *Sample) { s.LatencyMS = -0.1 }},
		{"negative pod health", func(s *Sample) { s.PodHealth = -0.01 }},
		{"error rate > 1", func(s *Sample) { s.ErrorRate = 1.01 }},
	}

	for _, tc := range invalidSamples {
		bad := makeSample("svc", 99)
		tc.mutate(&bad)
		err := rb.Push(bad)
		if !errors.Is(err, ErrInvalidSample) {
			t.Errorf("%s: Push err = %v, want ErrInvalidSample", tc.name, err)
		}
		if rb.Len() != 2 {
			t.Errorf("%s: Len() mutated to %d, want 2", tc.name, rb.Len())
		}
		if got, want := rb.Snapshot(), []Sample{s1, s2}; !reflect.DeepEqual(got, want) {
			t.Errorf("%s: Snapshot() mutated to %v, want %v", tc.name, got, want)
		}
	}
}

func TestRingBufferSnapshotMutationSafety(t *testing.T) {
	rb, err := NewRingBuffer(2)
	if err != nil {
		t.Fatalf("NewRingBuffer(2) failed: %v", err)
	}
	s1 := makeSample("svc", 1)
	s2 := makeSample("svc", 2)
	_ = rb.Push(s1)
	_ = rb.Push(s2)

	snap := rb.Snapshot()
	snap[0].LatencyMS = 99999
	snap[1].ServiceID = "mutated"

	feats := rb.FeatureSnapshot()
	feats[0][0] = 88888

	if got, want := rb.Snapshot(), []Sample{s1, s2}; !reflect.DeepEqual(got, want) {
		t.Fatalf("internal buffer mutated via Snapshot: got %v, want %v", got, want)
	}
	wantFeats := [][NumFeatures]float64{s1.Features(), s2.Features()}
	if got := rb.FeatureSnapshot(); !reflect.DeepEqual(got, wantFeats) {
		t.Fatalf("internal buffer mutated via FeatureSnapshot: got %v, want %v", got, wantFeats)
	}
}

func TestServiceBuffersIsolationAndInvalidRejection(t *testing.T) {
	sb, err := NewServiceBuffers(2)
	if err != nil {
		t.Fatalf("NewServiceBuffers(2) failed: %v", err)
	}

	if sb.Len("unknown") != 0 {
		t.Fatalf("unknown Len() = %d, want 0", sb.Len("unknown"))
	}
	if got := sb.Snapshot("unknown"); len(got) != 0 {
		t.Fatalf("unknown Snapshot() = %v, want empty", got)
	}
	if got := sb.FeatureSnapshot("unknown"); len(got) != 0 {
		t.Fatalf("unknown FeatureSnapshot() = %v, want empty", got)
	}

	// Invalid sample for a never-seen service must not create a phantom entry.
	bad := makeSample("phantom-svc", 1)
	bad.LatencyMS = math.NaN()
	if err := sb.Push(bad); !errors.Is(err, ErrInvalidSample) {
		t.Fatalf("Push invalid err = %v, want ErrInvalidSample", err)
	}
	if len(sb.ServiceIDs()) != 0 {
		t.Fatalf("phantom service created: ServiceIDs() = %v", sb.ServiceIDs())
	}

	b1 := makeSample("svc-b", 1)
	b2 := makeSample("svc-b", 2)
	b3 := makeSample("svc-b", 3)
	a1 := makeSample("svc-a", 10)

	for _, s := range []Sample{b1, a1, b2, b3} {
		if err := sb.Push(s); err != nil {
			t.Fatalf("Push %v failed: %v", s.ServiceID, err)
		}
	}

	if got, want := sb.ServiceIDs(), []string{"svc-a", "svc-b"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("ServiceIDs() = %v, want %v", got, want)
	}
	if sb.Len("svc-a") != 1 || sb.Len("svc-b") != 2 {
		t.Fatalf("Len svc-a=%d svc-b=%d, want 1 and 2", sb.Len("svc-a"), sb.Len("svc-b"))
	}
	if got, want := sb.Snapshot("svc-a"), []Sample{a1}; !reflect.DeepEqual(got, want) {
		t.Fatalf("svc-a Snapshot() = %v, want %v", got, want)
	}
	if got, want := sb.Snapshot("svc-b"), []Sample{b2, b3}; !reflect.DeepEqual(got, want) {
		t.Fatalf("svc-b Snapshot() = %v, want %v", got, want)
	}
	if got, want := sb.FeatureSnapshot("svc-b"), [][NumFeatures]float64{b2.Features(), b3.Features()}; !reflect.DeepEqual(got, want) {
		t.Fatalf("svc-b FeatureSnapshot() = %v, want %v", got, want)
	}
}

func TestServiceBuffersConcurrentAccess(t *testing.T) {
	sb, err := NewServiceBuffers(8)
	if err != nil {
		t.Fatalf("NewServiceBuffers(8) failed: %v", err)
	}

	var wg sync.WaitGroup
	for g := range 4 {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			svc := "svc-" + string(rune('a'+id))
			for i := range 50 {
				_ = sb.Push(makeSample(svc, i))
				_ = sb.Len(svc)
				_ = sb.Snapshot(svc)
				_ = sb.FeatureSnapshot(svc)
				_ = sb.ServiceIDs()
			}
		}(g)
	}
	wg.Wait()

	if len(sb.ServiceIDs()) != 4 {
		t.Fatalf("ServiceIDs() len = %d, want 4", len(sb.ServiceIDs()))
	}
	for _, id := range sb.ServiceIDs() {
		if sb.Len(id) != 8 {
			t.Fatalf("Len(%s) = %d, want 8", id, sb.Len(id))
		}
	}
}

func FuzzRingBufferPush(f *testing.F) {
	f.Add(uint8(3), []byte{0, 0, 0, 0, 1, 2, 3, 4})
	f.Add(uint8(1), []byte{0xff, 0xff})
	f.Add(uint8(0), []byte{1, 2, 3})

	f.Fuzz(func(t *testing.T, rawCap uint8, stream []byte) {
		capacity := int(rawCap%16) + 1
		rb, err := NewRingBuffer(capacity)
		if err != nil {
			t.Fatalf("NewRingBuffer(%d) unexpected error: %v", capacity, err)
		}

		// Decode stream into 33-byte sample records: 4 float64s + 1 flags byte.
		const recSize = 33
		var want []Sample
		for off := 0; off+recSize <= len(stream); off += recSize {
			rec := stream[off : off+recSize]
			svc := "svc-a"
			if rec[32]&1 != 0 {
				svc = ""
			}
			s := Sample{
				ServiceID:   svc,
				Timestamp:   time.Unix(int64(off), 0).UTC(),
				LatencyMS:   math.Float64frombits(binary.LittleEndian.Uint64(rec[0:8])),
				ErrorRate:   math.Float64frombits(binary.LittleEndian.Uint64(rec[8:16])),
				RequestRate: math.Float64frombits(binary.LittleEndian.Uint64(rec[16:24])),
				PodHealth:   math.Float64frombits(binary.LittleEndian.Uint64(rec[24:32])),
				Unavailable: rec[32]&2 != 0,
			}

			pushErr := rb.Push(s)
			if s.Validate() == nil {
				if pushErr != nil {
					t.Fatalf("valid sample rejected: %v", pushErr)
				}
				want = append(want, s)
				if len(want) > capacity {
					want = want[len(want)-capacity:]
				}
			} else if pushErr == nil {
				t.Fatalf("invalid sample accepted: %+v", s)
			}

			if rb.Cap() != capacity {
				t.Fatalf("Cap() = %d, want %d", rb.Cap(), capacity)
			}
			if rb.Len() != len(want) || rb.Len() > rb.Cap() {
				t.Fatalf("Len() = %d, want %d (Cap=%d)", rb.Len(), len(want), rb.Cap())
			}

			snap := rb.Snapshot()
			if len(snap) != len(want) {
				t.Fatalf("len(Snapshot()) = %d, want %d", len(snap), len(want))
			}
			feats := rb.FeatureSnapshot()
			if len(feats) != len(want) {
				t.Fatalf("len(FeatureSnapshot()) = %d, want %d", len(feats), len(want))
			}
			for i := range want {
				if snap[i] != want[i] {
					t.Fatalf("Snapshot()[%d] = %+v, want %+v", i, snap[i], want[i])
				}
				if feats[i] != want[i].Features() {
					t.Fatalf("FeatureSnapshot()[%d] = %v, want %v", i, feats[i], want[i].Features())
				}
			}
		}
	})
}
