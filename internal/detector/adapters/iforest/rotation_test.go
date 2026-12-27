package iforest

import (
	"errors"
	"math"
	"testing"

	"github.com/Pitaiya/observer/internal/detector/domain"
)

func TestIsolationForestRotateOldestValidation(t *testing.T) {
	base := [][domain.NumFeatures]float64{
		{10, 0.01, 100, 1.0},
		{11, 0.01, 105, 1.0},
		{12, 0.02, 110, 0.99},
		{10, 0.01, 98, 1.0},
	}
	forest, err := NewIsolationForest(base, 5, 4, 42)
	if err != nil {
		t.Fatalf("NewIsolationForest: %v", err)
	}

	origTrees := make([]*IsolationTree, len(forest.trees))
	copy(origTrees, forest.trees)

	tests := []struct {
		name      string
		data      [][domain.NumFeatures]float64
		batchSize int
		wantErr   error
	}{
		{"zero batch", base, 0, domain.ErrInvalidConfig},
		{"negative batch", base, -2, domain.ErrInvalidConfig},
		{"batch exceeds numTrees", base, 6, domain.ErrInvalidConfig},
		{"empty data", nil, 1, domain.ErrEmptyWindow},
		{"nan feature", [][domain.NumFeatures]float64{{math.NaN(), 0, 1, 1}}, 1, domain.ErrInvalidSample},
		{"inf feature", [][domain.NumFeatures]float64{{10, math.Inf(1), 1, 1}}, 1, domain.ErrInvalidSample},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := forest.RotateOldest(tc.data, tc.batchSize)
			if !errors.Is(err, tc.wantErr) {
				t.Fatalf("RotateOldest() err = %v, want %v", err, tc.wantErr)
			}
			if forest.nextReplace != 0 {
				t.Fatalf("nextReplace mutated on error: got %d, want 0", forest.nextReplace)
			}
			for i := range origTrees {
				if forest.trees[i] != origTrees[i] {
					t.Fatalf("tree[%d] mutated on validation error", i)
				}
			}
		})
	}
}

func TestIsolationForestRotateOldestFIFOWrapAround(t *testing.T) {
	data := [][domain.NumFeatures]float64{
		{10, 0.01, 100, 1.0},
		{11, 0.01, 105, 1.0},
		{12, 0.02, 110, 0.99},
		{10, 0.01, 98, 1.0},
	}
	forest, err := NewIsolationForest(data, 5, 4, 99)
	if err != nil {
		t.Fatalf("NewIsolationForest: %v", err)
	}

	gen0 := make([]*IsolationTree, len(forest.trees))
	copy(gen0, forest.trees)

	// Rotate 2 oldest trees: indices 0 and 1.
	if err := forest.RotateOldest(data, 2); err != nil {
		t.Fatalf("first RotateOldest: %v", err)
	}
	if forest.nextReplace != 2 {
		t.Fatalf("nextReplace = %d, want 2", forest.nextReplace)
	}
	for _, i := range []int{0, 1} {
		if forest.trees[i] == gen0[i] {
			t.Fatalf("tree[%d] was not replaced", i)
		}
	}
	for _, i := range []int{2, 3, 4} {
		if forest.trees[i] != gen0[i] {
			t.Fatalf("tree[%d] should remain untouched", i)
		}
	}

	gen1 := make([]*IsolationTree, len(forest.trees))
	copy(gen1, forest.trees)

	// Rotate 4 trees wrapping around: indices 2, 3, 4, 0. Index 1 must stay from gen1.
	if err := forest.RotateOldest(data, 4); err != nil {
		t.Fatalf("second RotateOldest: %v", err)
	}
	if forest.nextReplace != 1 {
		t.Fatalf("nextReplace = %d, want 1", forest.nextReplace)
	}
	for _, i := range []int{2, 3, 4, 0} {
		if forest.trees[i] == gen1[i] {
			t.Fatalf("tree[%d] was not replaced on wrap-around", i)
		}
	}
	if forest.trees[1] != gen1[1] {
		t.Fatalf("tree[1] should remain untouched after wrap-around")
	}

	score, err := forest.AnomalyScore([domain.NumFeatures]float64{10, 0.01, 100, 1.0})
	if err != nil {
		t.Fatalf("AnomalyScore after rotation: %v", err)
	}
	if math.IsNaN(score) || math.IsInf(score, 0) || score < 0 || score > 1 {
		t.Fatalf("score out of [0, 1]: %v", score)
	}
}
