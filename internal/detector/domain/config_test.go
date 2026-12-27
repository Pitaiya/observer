package domain

import (
	"errors"
	"math"
	"testing"
)

func TestConfigValidate(t *testing.T) {
	if err := DefaultConfig().Validate(); err != nil {
		t.Fatalf("DefaultConfig().Validate() unexpected error: %v", err)
	}

	cases := []struct {
		name   string
		mutate func(*Config)
	}{
		{"zero window size", func(c *Config) { c.WindowSize = 0 }},
		{"negative num trees", func(c *Config) { c.NumTrees = -1 }},
		{"zero subsample size", func(c *Config) { c.SubsampleSize = 0 }},
		{"zero rotation interval", func(c *Config) { c.RotationInterval = 0 }},
		{"zero rotation batch", func(c *Config) { c.RotationBatchSize = 0 }},
		{"rotation batch > num trees", func(c *Config) { c.RotationBatchSize = c.NumTrees + 1 }},
		{"negative warmup", func(c *Config) { c.WarmupSize = -1 }},
		{"zero fire consecutive", func(c *Config) { c.FireConsecutive = 0 }},
		{"zero resolve consecutive", func(c *Config) { c.ResolveConsecutive = 0 }},
		{"threshold <= 0", func(c *Config) { c.ScoreThreshold = 0 }},
		{"threshold >= 1", func(c *Config) { c.ScoreThreshold = 1 }},
		{"threshold NaN", func(c *Config) { c.ScoreThreshold = math.NaN() }},
		{"threshold +Inf", func(c *Config) { c.ScoreThreshold = math.Inf(1) }},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := DefaultConfig()
			tc.mutate(&cfg)
			if err := cfg.Validate(); !errors.Is(err, ErrInvalidConfig) {
				t.Fatalf("Validate() err = %v, want ErrInvalidConfig", err)
			}
		})
	}
}
