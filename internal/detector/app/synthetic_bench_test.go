package app

import (
	"math"
	"testing"
	"time"

	"github.com/Pitaiya/observer/internal/detector/adapters/buffer"
	"github.com/Pitaiya/observer/internal/detector/adapters/iforest"
	"github.com/Pitaiya/observer/internal/detector/domain"
	"github.com/Pitaiya/observer/internal/detector/ports"
)

func newHexagonalDetector(tb testing.TB) *AnomalyDetector {
	tb.Helper()
	cfg := domain.DefaultConfig()
	store, err := buffer.NewServiceBuffers(cfg.WindowSize)
	if err != nil {
		tb.Fatalf("NewServiceBuffers failed: %v", err)
	}
	factory := func(data [][domain.NumFeatures]float64) (ports.RotatingScorer, error) {
		return iforest.NewIsolationForest(data, cfg.NumTrees, cfg.SubsampleSize, cfg.Seed)
	}
	detector, err := NewAnomalyDetector(cfg, store, factory)
	if err != nil {
		tb.Fatalf("NewAnomalyDetector failed: %v", err)
	}
	return detector
}

func seasonalSample(serviceID string, step int, baseTime time.Time) domain.Sample {
	// Diurnal wave with period 48 steps (30-min intervals = 24h) so
	// DefaultConfig().WarmupSize (64) observes at least one full cycle.
	// Latency rises proportionally with request_rate to model legitimate bursts.
	phase := 2 * math.Pi * float64(step%48) / 48.0
	wave := 0.5 + 0.5*math.Sin(phase)
	jitter := 0.5 * math.Sin(float64(step)*1.7)
	return domain.Sample{
		ServiceID:   serviceID,
		Timestamp:   baseTime.Add(time.Duration(step) * 30 * time.Minute),
		LatencyMS:   45.0 + 35.0*wave + 2.0*jitter,
		ErrorRate:   0.004 + 0.002*wave,
		RequestRate: 80.0 + 160.0*wave + 5.0*jitter,
		PodHealth:   0.98 - 0.01*wave,
	}
}

func baselineSample(serviceID string, step int, baseTime time.Time) domain.Sample {
	// Sum of harmonics with mild spread models a concentrated normal baseline
	// with realistic tails (matching typical production telemetry).
	osc := (math.Sin(float64(step)*0.9) + math.Sin(float64(step)*2.3)) * 0.5
	osc2 := (math.Cos(float64(step)*1.3) + math.Cos(float64(step)*3.1)) * 0.5
	return domain.Sample{
		ServiceID:   serviceID,
		Timestamp:   baseTime.Add(time.Duration(step) * time.Minute),
		LatencyMS:   20.0 + 3.0*osc*osc*osc,
		ErrorRate:   0.005 + 0.002*math.Abs(osc2),
		RequestRate: 500.0 + 25.0*osc2*osc2*osc2,
		PodHealth:   0.97 + 0.02*osc,
	}
}

func latencySpikeSample(serviceID string, step int, baseTime time.Time) domain.Sample {
	s := baselineSample(serviceID, step, baseTime)
	if step >= 100 && step < 120 {
		// Dominant latency spike with secondary slowdown and slight error bump
		s.LatencyMS = 900.0 + 50.0*math.Sin(float64(step))
		s.ErrorRate = 0.03
		s.RequestRate = 250.0
		s.PodHealth = 0.70
	}
	return s
}

func gradualDegradationSample(serviceID string, step int, baseTime time.Time) domain.Sample {
	s := baselineSample(serviceID, step, baseTime)
	if step >= 100 {
		progress := math.Min(1.0, float64(step-100)/100.0)
		s.LatencyMS += 300.0 * progress
		s.ErrorRate = math.Min(1.0, s.ErrorRate+0.25*progress)
		s.RequestRate = math.Max(50.0, s.RequestRate-350.0*progress)
		s.PodHealth = math.Max(0.20, s.PodHealth-0.65*progress)
	}
	return s
}

func http500BurstSample(serviceID string, step int, baseTime time.Time) domain.Sample {
	s := baselineSample(serviceID, step, baseTime)
	if step >= 100 && step < 120 {
		// Dominant HTTP 500 error-rate burst with correlated impact on throughput/health
		s.ErrorRate = 0.75 + 0.10*math.Sin(float64(step))
		s.LatencyMS = 35.0
		s.RequestRate = 300.0
		s.PodHealth = 0.65
	}
	return s
}

func runBenchmarkScenario(b *testing.B, serviceID string, gen func(string, int, time.Time) domain.Sample) {
	b.Helper()
	baseTime := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	detector := newHexagonalDetector(b)

	// Warm up outside the measured loop so benchmarks capture steady-state
	// evaluation (scoring + rotation + hysteresis).
	const warmupSteps = 128
	for i := range warmupSteps {
		if _, err := detector.Evaluate(gen(serviceID, i, baseTime)); err != nil {
			b.Fatalf("warmup Evaluate(%d) failed: %v", i, err)
		}
	}

	b.ResetTimer()
	for i := range b.N {
		if _, err := detector.Evaluate(gen(serviceID, warmupSteps+i, baseTime)); err != nil {
			b.Fatalf("Evaluate(%d) failed: %v", i, err)
		}
	}
}

func BenchmarkDetectorSeasonalTraffic(b *testing.B) {
	runBenchmarkScenario(b, "svc-seasonal", seasonalSample)
}

func BenchmarkDetectorLatencySpike(b *testing.B) {
	runBenchmarkScenario(b, "svc-latency", latencySpikeSample)
}

func BenchmarkDetectorGradualDegradation(b *testing.B) {
	runBenchmarkScenario(b, "svc-degrade", gradualDegradationSample)
}

func BenchmarkDetectorHTTP500Burst(b *testing.B) {
	runBenchmarkScenario(b, "svc-500", http500BurstSample)
}

func TestSyntheticScenariosStability(t *testing.T) {
	baseTime := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)

	t.Run("seasonal traffic low false positive rate", func(t *testing.T) {
		detector := newHexagonalDetector(t)
		const totalSteps = 400
		const warmupSteps = 96
		firingCount := 0
		evaluated := 0

		for i := range totalSteps {
			res, err := detector.Evaluate(seasonalSample("svc-seasonal", i, baseTime))
			if err != nil {
				t.Fatalf("Evaluate(%d) failed: %v", i, err)
			}
			if res.Alert != "" && !res.Alert.Valid() {
				t.Fatalf("emitted non-canonical alert: %q", res.Alert)
			}
			if i >= warmupSteps && !res.InWarmup {
				evaluated++
				if res.Firing {
					firingCount++
				}
			}
		}

		rate := float64(firingCount) / float64(max(1, evaluated))
		t.Logf("seasonal traffic: firing=%d/%d (%.2f%%)", firingCount, evaluated, rate*100)
		if rate > 0.05 {
			t.Errorf("seasonal false firing rate too high: %.2f%% (want <= 5%%)", rate*100)
		}
	})

	t.Run("http 500 burst triggers error-rate-anomaly", func(t *testing.T) {
		detector := newHexagonalDetector(t)
		sawErrorRateFiring := false

		for i := range 140 {
			res, err := detector.Evaluate(http500BurstSample("svc-500", i, baseTime))
			if err != nil {
				t.Fatalf("Evaluate(%d) failed: %v", i, err)
			}
			if res.Alert != "" && !res.Alert.Valid() {
				t.Fatalf("emitted non-canonical alert: %q", res.Alert)
			}
			if res.Firing && res.State == domain.AlertStateFiring && res.Alert == domain.AlertErrorRateAnomaly {
				sawErrorRateFiring = true
			}
		}

		if !sawErrorRateFiring {
			t.Fatalf("expected %q to fire during HTTP 500 burst", domain.AlertErrorRateAnomaly)
		}
	})

	t.Run("latency spike triggers latency-anomaly", func(t *testing.T) {
		detector := newHexagonalDetector(t)
		sawLatencyFiring := false

		for i := range 140 {
			res, err := detector.Evaluate(latencySpikeSample("svc-latency", i, baseTime))
			if err != nil {
				t.Fatalf("Evaluate(%d) failed: %v", i, err)
			}
			if res.Alert != "" && !res.Alert.Valid() {
				t.Fatalf("emitted non-canonical alert: %q", res.Alert)
			}
			if res.Firing && res.State == domain.AlertStateFiring && res.Alert == domain.AlertLatencyAnomaly {
				sawLatencyFiring = true
			}
		}

		if !sawLatencyFiring {
			t.Fatalf("expected %q to fire during latency spike", domain.AlertLatencyAnomaly)
		}
	})

	t.Run("gradual degradation emits only canonical alerts", func(t *testing.T) {
		detector := newHexagonalDetector(t)
		firingCount := 0

		for i := range 220 {
			res, err := detector.Evaluate(gradualDegradationSample("svc-degrade", i, baseTime))
			if err != nil {
				t.Fatalf("Evaluate(%d) failed: %v", i, err)
			}
			if res.Alert != "" && !res.Alert.Valid() {
				t.Fatalf("emitted non-canonical alert: %q", res.Alert)
			}
			if res.Firing {
				firingCount++
			}
		}

		t.Logf("gradual degradation: firing steps=%d", firingCount)
	})
}
