package iforest

import (
	"fmt"
	"math/rand/v2"

	"github.com/Pitaiya/observer/internal/detector/domain"
	"github.com/Pitaiya/observer/internal/detector/ports"
)

// Compile-time check that IsolationForest implements ports.AnomalyScorer.
var _ ports.AnomalyScorer = (*IsolationForest)(nil)

// IsolationForest is a pure-Go ensemble of IsolationTree instances that scores
// 4-dimensional feature vectors in [0, 1].
//
// Score interpretation:
//   - close to 1.0: strong anomaly (isolated very close to the root);
//   - around 0.5:   typical point with no clear separation signal;
//   - close to 0.0: dense inlier (deep average path length).
type IsolationForest struct {
	trees         []*IsolationTree
	subsampleSize int
	numTrees      int
	maxDepth      int
	normFactor    float64
	rng           *rand.Rand
	math          *MLMath
}

// NewIsolationForest builds an IsolationForest from data using numTrees trees.
// Each tree is trained on a random subsample (without replacement) of size
// psi = min(subsampleSize, len(data)) and capped at maxDepth = ceil(log2(psi)).
//
// Passing the same seed produces an identical forest and deterministic scores.
func NewIsolationForest(data [][domain.NumFeatures]float64, numTrees, subsampleSize int, seed int64) (*IsolationForest, error) {
	if numTrees <= 0 {
		return nil, fmt.Errorf("%w: num_trees must be > 0", domain.ErrInvalidConfig)
	}
	if subsampleSize <= 0 {
		return nil, fmt.Errorf("%w: subsample_size must be > 0", domain.ErrInvalidConfig)
	}
	if len(data) == 0 {
		return nil, domain.ErrEmptyWindow
	}

	calc := NewMLMath()
	for i, point := range data {
		if err := calc.ValidateFeatureVector(point); err != nil {
			return nil, fmt.Errorf("data[%d]: %w", i, err)
		}
	}

	effectiveSubsample := min(subsampleSize, len(data))
	maxDepth := calc.MaxDepth(effectiveSubsample)

	// Derive both PCG state words from seed using a golden-ratio mix so even
	// small sequential seeds (0, 1, 2, ...) yield independent streams.
	rng := rand.New(rand.NewPCG(uint64(seed), uint64(seed)^0x9e3779b97f4a7c15))
	trees := make([]*IsolationTree, numTrees)
	for i := range numTrees {
		sample := calc.DrawSubsample(data, effectiveSubsample, rng)
		trees[i] = BuildIsolationTree(sample, maxDepth, rng, calc)
	}

	return &IsolationForest{
		trees:         trees,
		subsampleSize: effectiveSubsample,
		numTrees:      numTrees,
		maxDepth:      maxDepth,
		normFactor:    calc.ExpectedPathLength(effectiveSubsample),
		rng:           rng,
		math:          calc,
	}, nil
}

// AnomalyScore returns the normalized Isolation Forest score
// s(x, n) = 2^(-E(h(x)) / c(n)) in [0, 1] for point.
func (f *IsolationForest) AnomalyScore(point [domain.NumFeatures]float64) (float64, error) {
	if err := f.math.ValidateFeatureVector(point); err != nil {
		return 0, err
	}

	totalPathLength := 0.0
	for _, tree := range f.trees {
		totalPathLength += tree.PathLength(point)
	}
	avgPathLength := totalPathLength / float64(len(f.trees))
	return f.math.AnomalyScore(avgPathLength, f.normFactor), nil
}
