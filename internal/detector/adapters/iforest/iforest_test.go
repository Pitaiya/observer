package iforest

import (
	"errors"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/Pitaiya/observer/internal/detector/domain"
)

func TestMLMathExpectedPathLength(t *testing.T) {
	calc := NewMLMath()
	if got := calc.ExpectedPathLength(0); got != 0 {
		t.Fatalf("c(0) = %v, want 0", got)
	}
	if got := calc.ExpectedPathLength(1); got != 0 {
		t.Fatalf("c(1) = %v, want 0", got)
	}
	if got := calc.ExpectedPathLength(2); got != 1 {
		t.Fatalf("c(2) = %v, want 1", got)
	}
	got256 := calc.ExpectedPathLength(256)
	want256 := 10.244770920116851
	if math.Abs(got256-want256) > 1e-4 {
		t.Fatalf("c(256) = %v, want ~%v", got256, want256)
	}
}

func TestMLMathAnomalyScore(t *testing.T) {
	calc := NewMLMath()
	if got := calc.AnomalyScore(0, 0); got != 0.5 {
		t.Fatalf("neutral score = %v, want 0.5", got)
	}
	if got := calc.AnomalyScore(10, 10); math.Abs(got-0.5) > 1e-9 {
		t.Fatalf("equal path and c(n) score = %v, want 0.5", got)
	}
	if got := calc.AnomalyScore(1, 10); got <= 0.8 {
		t.Fatalf("short path score = %v, want > 0.8", got)
	}
}

func TestIsolationTreePathLength(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 13))
	calc := NewMLMath()
	points := [][domain.NumFeatures]float64{
		{10, 0.01, 100, 1.0},
		{11, 0.01, 105, 1.0},
		{12, 0.02, 110, 0.99},
		{10, 0.01, 98, 1.0},
	}
	tree := BuildIsolationTree(points, calc.MaxDepth(len(points)), rng, calc)
	pl := tree.PathLength([domain.NumFeatures]float64{10, 0.01, 100, 1.0})
	if math.IsNaN(pl) || pl < 0 {
		t.Fatalf("invalid PathLength = %v", pl)
	}
}

func TestIsolationForestValidation(t *testing.T) {
	validData := [][domain.NumFeatures]float64{{10, 0.01, 100, 1.0}}

	if _, err := NewIsolationForest(validData, 0, 16, 1); !errors.Is(err, domain.ErrInvalidConfig) {
		t.Fatalf("numTrees=0: got %v, want ErrInvalidConfig", err)
	}
	if _, err := NewIsolationForest(validData, 10, 0, 1); !errors.Is(err, domain.ErrInvalidConfig) {
		t.Fatalf("subsampleSize=0: got %v, want ErrInvalidConfig", err)
	}
	if _, err := NewIsolationForest(nil, 10, 16, 1); !errors.Is(err, domain.ErrEmptyWindow) {
		t.Fatalf("nil data: got %v, want ErrEmptyWindow", err)
	}
	if _, err := NewIsolationForest([][domain.NumFeatures]float64{{10, math.NaN(), 100, 1.0}}, 10, 16, 1); !errors.Is(err, domain.ErrInvalidSample) {
		t.Fatalf("NaN training data: got %v, want ErrInvalidSample", err)
	}

	f, err := NewIsolationForest(validData, 10, 16, 42)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	for name, p := range map[string][domain.NumFeatures]float64{
		"NaN":  {math.NaN(), 0, 0, 1},
		"+Inf": {0, math.Inf(1), 0, 1},
		"-Inf": {0, 0, math.Inf(-1), 1},
	} {
		if _, err := f.AnomalyScore(p); !errors.Is(err, domain.ErrInvalidSample) {
			t.Fatalf("AnomalyScore(%s): got %v, want ErrInvalidSample", name, err)
		}
	}
}

func TestIsolationForestReproducibility(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	data := make([][domain.NumFeatures]float64, 128)
	for i := range data {
		data[i] = [domain.NumFeatures]float64{
			20 + rng.NormFloat64()*3,
			0.01 + math.Abs(rng.NormFloat64()*0.005),
			200 + rng.NormFloat64()*20,
			1.0,
		}
	}

	f1, err := NewIsolationForest(data, 50, 64, 12345)
	if err != nil {
		t.Fatalf("f1: %v", err)
	}
	f2, err := NewIsolationForest(data, 50, 64, 12345)
	if err != nil {
		t.Fatalf("f2: %v", err)
	}

	probe := [domain.NumFeatures]float64{45, 0.15, 180, 0.8}
	s1, err := f1.AnomalyScore(probe)
	if err != nil {
		t.Fatalf("s1: %v", err)
	}
	s2, err := f2.AnomalyScore(probe)
	if err != nil {
		t.Fatalf("s2: %v", err)
	}
	if s1 != s2 {
		t.Fatalf("same seed produced different scores: %v vs %v", s1, s2)
	}
}

func TestIsolationForestDegenerateCases(t *testing.T) {
	t.Run("single point", func(t *testing.T) {
		f, err := NewIsolationForest([][domain.NumFeatures]float64{{10, 0.01, 100, 1}}, 20, 64, 7)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		score, err := f.AnomalyScore([domain.NumFeatures]float64{10, 0.01, 100, 1})
		if err != nil {
			t.Fatalf("AnomalyScore error: %v", err)
		}
		if score != 0.5 {
			t.Fatalf("single point score = %v, want 0.5", score)
		}
	})

	t.Run("all identical points", func(t *testing.T) {
		data := make([][domain.NumFeatures]float64, 32)
		for i := range data {
			data[i] = [domain.NumFeatures]float64{25, 0.02, 150, 1.0}
		}
		f, err := NewIsolationForest(data, 50, 32, 7)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		score, err := f.AnomalyScore([domain.NumFeatures]float64{25, 0.02, 150, 1.0})
		if err != nil {
			t.Fatalf("AnomalyScore error: %v", err)
		}
		if math.IsNaN(score) || score < 0 || score > 1 {
			t.Fatalf("invalid score: %v", score)
		}
	})

	t.Run("constant subset of features", func(t *testing.T) {
		rng := rand.New(rand.NewPCG(7, 8))
		data := make([][domain.NumFeatures]float64, 64)
		for i := range data {
			data[i] = [domain.NumFeatures]float64{10 + rng.Float64()*5, 0.01, 100, 1.0}
		}
		f, err := NewIsolationForest(data, 50, 64, 11)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		normal, _ := f.AnomalyScore([domain.NumFeatures]float64{12.5, 0.01, 100, 1.0})
		outlier, _ := f.AnomalyScore([domain.NumFeatures]float64{500, 0.01, 100, 1.0})
		if outlier <= normal {
			t.Fatalf("expected outlier (%v) > normal (%v)", outlier, normal)
		}
	})
}

func TestIsolationForestOutlierDetection(t *testing.T) {
	rng := rand.New(rand.NewPCG(100, 200))
	const n = 256
	data := make([][domain.NumFeatures]float64, n)
	for i := range data {
		data[i] = [domain.NumFeatures]float64{
			20 + rng.NormFloat64()*2,
			0.01 + math.Abs(rng.NormFloat64()*0.002),
			500 + rng.NormFloat64()*15,
			0.95 + rng.Float64()*0.05,
		}
	}

	f, err := NewIsolationForest(data, 100, 256, 42)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	sumNormal := 0.0
	for _, p := range data {
		s, err := f.AnomalyScore(p)
		if err != nil {
			t.Fatalf("AnomalyScore error: %v", err)
		}
		sumNormal += s
	}
	meanNormal := sumNormal / float64(n)

	outlierScore, err := f.AnomalyScore([domain.NumFeatures]float64{500, 0.85, 50, 0.2})
	if err != nil {
		t.Fatalf("outlier AnomalyScore error: %v", err)
	}
	if outlierScore <= meanNormal+0.15 {
		t.Fatalf("outlier score %v not meaningfully above mean normal %v", outlierScore, meanNormal)
	}
}

func TestIsolationForestScoreBounds(t *testing.T) {
	rng := rand.New(rand.NewPCG(314, 159))
	data := make([][domain.NumFeatures]float64, 100)
	for i := range data {
		data[i] = [domain.NumFeatures]float64{
			rng.Float64() * 100,
			rng.Float64(),
			rng.Float64() * 1000,
			rng.Float64(),
		}
	}

	f, err := NewIsolationForest(data, 64, 64, 2718)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	for i := range 200 {
		p := [domain.NumFeatures]float64{
			(rng.Float64() - 0.5) * 10000,
			(rng.Float64() - 0.5) * 100,
			(rng.Float64() - 0.5) * 10000,
			(rng.Float64() - 0.5) * 100,
		}
		s, err := f.AnomalyScore(p)
		if err != nil {
			t.Fatalf("trial %d AnomalyScore error: %v", i, err)
		}
		if math.IsNaN(s) || math.IsInf(s, 0) || s < 0 || s > 1 {
			t.Fatalf("trial %d score out of [0, 1]: %v", i, s)
		}
	}
}
