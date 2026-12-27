package domain

import "time"

// Result captures the outcome of evaluating a single service Sample.
type Result struct {
	ServiceID     string
	Score         float64
	BaselineScore float64
	Alert         AlertName
	State         AlertState
	InWarmup      bool
	Firing        bool
	Timestamp     time.Time
}
