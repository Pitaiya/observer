package iforest

import (
	"encoding/json"
	"math"
	"os"
	"strconv"
	"testing"

	"github.com/Pitaiya/observer/internal/detector/domain"
)

const oracleFixtureEnv = "IFO_ORACLE_FIXTURE"

type oracleFixture struct {
	CValues       map[string]float64 `json:"c_values"`
	NormalScores  []float64          `json:"normal_scores"`
	OutlierScores []float64          `json:"outlier_scores"`
	MeanNormal    float64            `json:"mean_normal"`
	MeanOutlier   float64            `json:"mean_outlier"`
	SeparationGap float64            `json:"separation_gap"`
	AUC           float64            `json:"auc"`
}

func lcgNext(state uint64) (uint64, float64) {
	next := state*6364136223846793005 + 1442695040888963407
	unit := float64(next>>11) / float64(uint64(1)<<53)
	return next, unit
}

func lcgNormal(state uint64) (uint64, float64) {
	// Approximate standard normal via Irwin-Hall (sum of 12 uniforms - 6).
	total := 0.0
	for range 12 {
		var u float64
		state, u = lcgNext(state)
		total += u
	}
	return state, total - 6.0
}

// generateParityDataset produces the deterministic synthetic dataset shared
// with scripts/iforest_oracle.py.
// Features are [latency_ms, error_rate, request_rate, pod_health].
func generateParityDataset(numNormal, numOutliers int) (normal, outliers [][domain.NumFeatures]float64) {
	state := uint64(0x5EED123456789ABC)

	normal = make([][domain.NumFeatures]float64, numNormal)
	for i := range numNormal {
		var z0, z1, z2, z3 float64
		state, z0 = lcgNormal(state)
		state, z1 = lcgNormal(state)
		state, z2 = lcgNormal(state)
		state, z3 = lcgNormal(state)
		normal[i] = [domain.NumFeatures]float64{
			max(5.0, 20.0+z0*2.0),
			min(1.0, max(0.0, 0.01+math.Abs(z1)*0.002)),
			max(10.0, 500.0+z2*15.0),
			min(1.0, max(0.5, 0.96+z3*0.015)),
		}
	}

	outliers = make([][domain.NumFeatures]float64, numOutliers)
	for i := range numOutliers {
		var u0, u1 float64
		state, u0 = lcgNext(state)
		state, u1 = lcgNext(state)
		switch i % 3 {
		case 0:
			// Latency spike with cascading slowdown and errors
			outliers[i] = [domain.NumFeatures]float64{450.0 + u0*250.0, 0.25 + u1*0.15, 80.0, 0.35 + u0*0.15}
		case 1:
			// Severe HTTP error burst with degraded latency/health
			outliers[i] = [domain.NumFeatures]float64{180.0 + u0*80.0, 0.65 + u1*0.30, 120.0, 0.25 + u1*0.15}
		default:
			// Pod health collapse + elevated latency and errors
			outliers[i] = [domain.NumFeatures]float64{320.0 + u0*120.0, 0.40 + u1*0.25, 50.0, 0.10 + u0*0.15}
		}
	}

	return normal, outliers
}

func mean(values []float64) float64 {
	if len(values) == 0 {
		return 0
	}
	sum := 0.0
	for _, v := range values {
		sum += v
	}
	return sum / float64(len(values))
}

func rocAUC(normalScores, outlierScores []float64) float64 {
	if len(normalScores) == 0 || len(outlierScores) == 0 {
		return 0
	}
	wins := 0.0
	for _, o := range outlierScores {
		for _, n := range normalScores {
			switch {
			case o > n:
				wins += 1.0
			case o == n:
				wins += 0.5
			}
		}
	}
	return wins / float64(len(normalScores)*len(outlierScores))
}

func TestExpectedPathLengthParity(t *testing.T) {
	calc := NewMLMath()
	refValues := []int{0, 1, 2, 10, 64, 128, 256, 512}

	for _, n := range refValues {
		var want float64
		switch {
		case n <= 1:
			want = 0
		case n == 2:
			want = 1
		default:
			nf := float64(n)
			want = 2 * (math.Log(nf-1) + eulerGamma - (nf-1)/nf)
		}

		got := calc.ExpectedPathLength(n)
		if math.Abs(got-want) > 1e-12 {
			t.Errorf("ExpectedPathLength(%d) = %.15f, want %.15f", n, got, want)
		}
	}
}

func TestAnomalyScoreFormulaParity(t *testing.T) {
	calc := NewMLMath()
	normFactor := calc.ExpectedPathLength(256)

	cases := []struct {
		name       string
		avgPath    float64
		normFactor float64
		want       float64
	}{
		{"zero norm factor returns baseline", 5.0, 0.0, 0.5},
		{"avg path equals norm factor", normFactor, normFactor, 0.5},
		{"zero avg path returns 1", 0.0, normFactor, 1.0},
		{"short path near root", 1.5, normFactor, math.Pow(2, -1.5/normFactor)},
		{"typical path", 9.2, normFactor, math.Pow(2, -9.2/normFactor)},
		{"deep path", 18.0, normFactor, math.Pow(2, -18.0/normFactor)},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := calc.AnomalyScore(tc.avgPath, tc.normFactor)
			if math.Abs(got-tc.want) > 1e-12 {
				t.Fatalf("AnomalyScore(%v, %v) = %.15f, want %.15f", tc.avgPath, tc.normFactor, got, tc.want)
			}
			if got < 0 || got > 1 {
				t.Fatalf("AnomalyScore out of [0, 1]: %v", got)
			}
		})
	}
}

func TestDistributionalParity(t *testing.T) {
	normal, outliers := generateParityDataset(256, 24)
	forest, err := NewIsolationForest(normal, 100, 256, 42)
	if err != nil {
		t.Fatalf("NewIsolationForest failed: %v", err)
	}

	normalScores := make([]float64, len(normal))
	for i, pt := range normal {
		score, err := forest.AnomalyScore(pt)
		if err != nil {
			t.Fatalf("scoring normal[%d]: %v", i, err)
		}
		if score < 0 || score > 1 {
			t.Fatalf("normal[%d] score out of [0, 1]: %v", i, score)
		}
		normalScores[i] = score
	}

	outlierScores := make([]float64, len(outliers))
	for i, pt := range outliers {
		score, err := forest.AnomalyScore(pt)
		if err != nil {
			t.Fatalf("scoring outlier[%d]: %v", i, err)
		}
		if score < 0 || score > 1 {
			t.Fatalf("outlier[%d] score out of [0, 1]: %v", i, score)
		}
		outlierScores[i] = score
	}

	meanNormal := mean(normalScores)
	meanOutlier := mean(outlierScores)
	gap := meanOutlier - meanNormal
	auc := rocAUC(normalScores, outlierScores)

	t.Logf("Go IsolationForest parity metrics: mean_normal=%.4f mean_outlier=%.4f gap=%.4f auc=%.4f",
		meanNormal, meanOutlier, gap, auc)

	if meanNormal >= 0.55 {
		t.Errorf("mean_normal = %.4f, want < 0.55", meanNormal)
	}
	if meanOutlier <= 0.65 {
		t.Errorf("mean_outlier = %.4f, want > 0.65", meanOutlier)
	}
	if gap <= 0.15 {
		t.Errorf("separation_gap = %.4f, want > 0.15", gap)
	}
	if auc < 0.95 {
		t.Errorf("roc_auc = %.4f, want >= 0.95", auc)
	}
}

func TestOracleFixtureParity(t *testing.T) {
	fixturePath := os.Getenv(oracleFixtureEnv)
	if fixturePath == "" {
		t.Skipf("%s not set; run scripts/iforest_oracle.py --output <path> to enable cross-language comparison", oracleFixtureEnv)
	}

	raw, err := os.ReadFile(fixturePath)
	if err != nil {
		t.Fatalf("reading fixture %q: %v", fixturePath, err)
	}

	var fixture oracleFixture
	if err := json.Unmarshal(raw, &fixture); err != nil {
		t.Fatalf("parsing fixture %q: %v", fixturePath, err)
	}

	calc := NewMLMath()
	const cTol = 1e-9
	for key, want := range fixture.CValues {
		n, err := strconv.Atoi(key)
		if err != nil {
			t.Fatalf("invalid c_values key %q: %v", key, err)
		}
		got := calc.ExpectedPathLength(n)
		if math.Abs(got-want) > cTol {
			t.Errorf("c(%d) mismatch vs Python oracle: got %.12f, want %.12f (tol %.1e)", n, got, want, cTol)
		}
	}

	normal, outliers := generateParityDataset(256, 24)
	forest, err := NewIsolationForest(normal, 100, 256, 42)
	if err != nil {
		t.Fatalf("NewIsolationForest failed: %v", err)
	}

	normalScores := make([]float64, len(normal))
	for i, pt := range normal {
		normalScores[i], err = forest.AnomalyScore(pt)
		if err != nil {
			t.Fatalf("scoring normal[%d]: %v", i, err)
		}
	}
	outlierScores := make([]float64, len(outliers))
	for i, pt := range outliers {
		outlierScores[i], err = forest.AnomalyScore(pt)
		if err != nil {
			t.Fatalf("scoring outlier[%d]: %v", i, err)
		}
	}

	meanNormal := mean(normalScores)
	meanOutlier := mean(outlierScores)
	auc := rocAUC(normalScores, outlierScores)

	const distTol = 0.05
	if math.Abs(meanNormal-fixture.MeanNormal) > distTol {
		t.Errorf("mean_normal mismatch vs Python oracle: got %.4f, want %.4f (tol %.2f)", meanNormal, fixture.MeanNormal, distTol)
	}
	if math.Abs(meanOutlier-fixture.MeanOutlier) > distTol {
		t.Errorf("mean_outlier mismatch vs Python oracle: got %.4f, want %.4f (tol %.2f)", meanOutlier, fixture.MeanOutlier, distTol)
	}
	if math.Abs(auc-fixture.AUC) > distTol {
		t.Errorf("auc mismatch vs Python oracle: got %.4f, want %.4f (tol %.2f)", auc, fixture.AUC, distTol)
	}
}
