package buffer

import (
	"encoding/binary"
	"errors"
	"math"
	"reflect"
	"sync"
	"testing"
	"time"

	"github.com/Pitaiya/observer/internal/detector/domain"
)

func makeSample(serviceID string, seq int) domain.Sample {
	return domain.Sample{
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
		if !errors.Is(err, domain.ErrInvalidConfig) {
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
		if !errors.Is(err, domain.ErrInvalidConfig) {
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

	s1 := makeSample("svc", 1)
	s2 := makeSample("svc", 2)
	s3 := makeSample("svc", 3)
	s4 := makeSample("svc", 4)
	s5 := makeSample("svc", 5)

	for _, s := range []domain.Sample{s1, s2, s3, s4, s5} {
		if err := rb.Push(s); err != nil {
			t.Fatalf("Push failed: %v", err)
		}
	}
	if rb.Len() != 3 || rb.Cap() != 3 {
		t.Fatalf("after wrap Len=%d Cap=%d, want 3 and 3", rb.Len(), rb.Cap())
	}
	want := []domain.Sample{s3, s4, s5}
	if got := rb.Snapshot(); !reflect.DeepEqual(got, want) {
		t.Fatalf("wrap Snapshot() = %v, want %v", got, want)
	}
	wantFeats := [][domain.NumFeatures]float64{s3.Features(), s4.Features(), s5.Features()}
	if got := rb.FeatureSnapshot(); !reflect.DeepEqual(got, wantFeats) {
		t.Fatalf("wrap FeatureSnapshot() = %v, want %v", got, wantFeats)
	}
}

func TestRingBufferRejectsInvalidSampleWithoutMutation(t *testing.T) {
	rb, err := NewRingBuffer(3)
	if err != nil {
		t.Fatalf("NewRingBuffer(3) failed: %v", err)
	}
	s1 := makeSample("svc", 1)
	s2 := makeSample("svc", 2)
	_ = rb.Push(s1)
	_ = rb.Push(s2)

	bad := makeSample("svc", 99)
	bad.LatencyMS = math.NaN()
	if err := rb.Push(bad); !errors.Is(err, domain.ErrInvalidSample) {
		t.Fatalf("Push invalid err = %v, want ErrInvalidSample", err)
	}
	if rb.Len() != 2 {
		t.Fatalf("Len() mutated to %d, want 2", rb.Len())
	}
	if got, want := rb.Snapshot(), []domain.Sample{s1, s2}; !reflect.DeepEqual(got, want) {
		t.Fatalf("Snapshot() mutated to %v, want %v", got, want)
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
	feats := rb.FeatureSnapshot()
	feats[0][0] = 88888

	if got, want := rb.Snapshot(), []domain.Sample{s1, s2}; !reflect.DeepEqual(got, want) {
		t.Fatalf("internal buffer mutated via Snapshot: got %v, want %v", got, want)
	}
}

func TestServiceBuffersIsolationAndConcurrency(t *testing.T) {
	sb, err := NewServiceBuffers(8)
	if err != nil {
		t.Fatalf("NewServiceBuffers(8) failed: %v", err)
	}

	bad := makeSample("phantom", 1)
	bad.LatencyMS = math.Inf(1)
	if err := sb.Push(bad); !errors.Is(err, domain.ErrInvalidSample) {
		t.Fatalf("Push invalid err = %v, want ErrInvalidSample", err)
	}
	if len(sb.ServiceIDs()) != 0 {
		t.Fatalf("phantom service created: %v", sb.ServiceIDs())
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

	if got, want := sb.ServiceIDs(), []string{"svc-a", "svc-b", "svc-c", "svc-d"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("ServiceIDs() = %v, want %v", got, want)
	}
}

func FuzzRingBufferPush(f *testing.F) {
	f.Add(uint8(3), []byte{0, 0, 0, 0, 1, 2, 3, 4})
	f.Fuzz(func(t *testing.T, rawCap uint8, stream []byte) {
		capacity := int(rawCap%16) + 1
		rb, err := NewRingBuffer(capacity)
		if err != nil {
			t.Fatalf("NewRingBuffer(%d) error: %v", capacity, err)
		}
		const recSize = 33
		var want []domain.Sample
		for off := 0; off+recSize <= len(stream); off += recSize {
			rec := stream[off : off+recSize]
			svc := "svc-a"
			if rec[32]&1 != 0 {
				svc = ""
			}
			s := domain.Sample{
				ServiceID:   svc,
				Timestamp:   time.Unix(int64(off), 0).UTC(),
				LatencyMS:   math.Float64frombits(binary.LittleEndian.Uint64(rec[0:8])),
				ErrorRate:   math.Float64frombits(binary.LittleEndian.Uint64(rec[8:16])),
				RequestRate: math.Float64frombits(binary.LittleEndian.Uint64(rec[16:24])),
				PodHealth:   math.Float64frombits(binary.LittleEndian.Uint64(rec[24:32])),
				Unavailable: rec[32]&2 != 0,
			}
			err := rb.Push(s)
			if s.Validate() == nil {
				if err != nil {
					t.Fatalf("valid sample rejected: %v", err)
				}
				want = append(want, s)
				if len(want) > capacity {
					want = want[len(want)-capacity:]
				}
			} else if err == nil {
				t.Fatalf("invalid sample accepted: %+v", s)
			}
			if rb.Len() != len(want) {
				t.Fatalf("Len() = %d, want %d", rb.Len(), len(want))
			}
		}
	})
}
