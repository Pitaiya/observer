package domain

import (
	"fmt"
	"math"
)

// Config holds the hyperparameters controlling windowing, Isolation Forest
// training, incremental tree rotation, warmup, and alert hysteresis.
type Config struct {
	WindowSize         int
	NumTrees           int
	SubsampleSize      int
	RotationInterval   int
	RotationBatchSize  int
	WarmupSize         int
	FireConsecutive    int
	ResolveConsecutive int
	ScoreThreshold     float64
	Seed               int64
}

// DefaultConfig returns sensible v1 defaults for the anomaly detector.
func DefaultConfig() Config {
	return Config{
		WindowSize:         256,
		NumTrees:           100,
		SubsampleSize:      256,
		RotationInterval:   64,
		RotationBatchSize:  10,
		WarmupSize:         64,
		FireConsecutive:    3,
		ResolveConsecutive: 5,
		ScoreThreshold:     0.65,
		Seed:               0,
	}
}

// Validate verifies that all required hyperparameters are within valid bounds.
func (c Config) Validate() error {
	if c.WindowSize <= 0 {
		return fmt.Errorf("%w: window_size must be > 0", ErrInvalidConfig)
	}
	if c.NumTrees <= 0 {
		return fmt.Errorf("%w: num_trees must be > 0", ErrInvalidConfig)
	}
	if c.SubsampleSize <= 0 {
		return fmt.Errorf("%w: subsample_size must be > 0", ErrInvalidConfig)
	}
	if c.RotationInterval <= 0 {
		return fmt.Errorf("%w: rotation_interval must be > 0", ErrInvalidConfig)
	}
	if c.RotationBatchSize <= 0 || c.RotationBatchSize > c.NumTrees {
		return fmt.Errorf("%w: rotation_batch_size must be in [1, num_trees]", ErrInvalidConfig)
	}
	if c.WarmupSize < 0 {
		return fmt.Errorf("%w: warmup_size must be >= 0", ErrInvalidConfig)
	}
	if c.FireConsecutive <= 0 {
		return fmt.Errorf("%w: fire_consecutive must be > 0", ErrInvalidConfig)
	}
	if c.ResolveConsecutive <= 0 {
		return fmt.Errorf("%w: resolve_consecutive must be > 0", ErrInvalidConfig)
	}
	if math.IsNaN(c.ScoreThreshold) || math.IsInf(c.ScoreThreshold, 0) || c.ScoreThreshold <= 0 || c.ScoreThreshold >= 1 {
		return fmt.Errorf("%w: score_threshold must be finite and in (0, 1)", ErrInvalidConfig)
	}
	return nil
}
