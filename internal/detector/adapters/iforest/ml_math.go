package iforest

import (
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/Pitaiya/observer/internal/detector/domain"
)

// eulerGamma is the Euler-Mascheroni constant used to approximate the harmonic
// number H(i) ≈ ln(i) + eulerGamma when computing c(n).
const eulerGamma = 0.5772156649015329

// MLMath encapsulates the pure mathematical calculations used by IsolationTree
// and IsolationForest (normalization, scoring, validation, and subsampling).
type MLMath struct{}

// NewMLMath returns a stateless MLMath calculator.
func NewMLMath() *MLMath {
	return &MLMath{}
}

// ExpectedPathLength computes c(n), the average path length of an unsuccessful
// search in a Binary Search Tree with n nodes (Liu, Ting & Zhou, 2008).
//
// In Isolation Forest, c(n) serves two purposes:
//   - normalizing the ensemble's average path length E(h(x)) into a score;
//   - estimating the remaining path length for unsplit points inside a leaf
//     that stopped early at maxDepth.
func (m *MLMath) ExpectedPathLength(n int) float64 {
	if n <= 1 {
		return 0
	}
	if n == 2 {
		return 1
	}
	nf := float64(n)
	harmonic := math.Log(nf-1) + eulerGamma
	return 2 * (harmonic - (nf-1)/nf)
}

// MaxDepth returns the Isolation Forest tree height limit ceil(log2(psi)).
// Anomalies separate from normal points well above this average height.
func (m *MLMath) MaxDepth(subsampleSize int) int {
	if subsampleSize <= 1 {
		return 0
	}
	return int(math.Ceil(math.Log2(float64(subsampleSize))))
}

// AnomalyScore maps the ensemble's average path length E(h(x)) and
// normalization factor c(n) into [0, 1] using s(x, n) = 2^(-E(h(x)) / c(n)).
//
// When normFactor == 0 (effective subsample size <= 1), it returns the
// neutral baseline 0.5 because no isolation signal can be computed.
func (m *MLMath) AnomalyScore(avgPathLength, normFactor float64) float64 {
	if normFactor == 0 {
		return 0.5
	}
	score := math.Pow(2, -avgPathLength/normFactor)
	if score < 0 {
		return 0
	}
	if score > 1 {
		return 1
	}
	return score
}

// ValidateFeatureVector rejects non-finite values (NaN, +Inf, -Inf) before they
// can corrupt bounding boxes, split points, or path-length averages.
func (m *MLMath) ValidateFeatureVector(point [domain.NumFeatures]float64) error {
	for featureIdx, value := range point {
		if math.IsNaN(value) || math.IsInf(value, 0) {
			return fmt.Errorf("%w: feature[%d] must be finite", domain.ErrInvalidSample, featureIdx)
		}
	}
	return nil
}

// DrawSubsample selects sampleSize points from data uniformly at random
// without replacement using a partial Fisher-Yates shuffle on indices.
func (m *MLMath) DrawSubsample(data [][domain.NumFeatures]float64, sampleSize int, rng *rand.Rand) [][domain.NumFeatures]float64 {
	n := len(data)
	indices := make([]int, n)
	for i := range n {
		indices[i] = i
	}

	subsample := make([][domain.NumFeatures]float64, sampleSize)
	for i := range sampleSize {
		swapIdx := i + rng.IntN(n-i)
		indices[i], indices[swapIdx] = indices[swapIdx], indices[i]
		subsample[i] = data[indices[i]]
	}
	return subsample
}
