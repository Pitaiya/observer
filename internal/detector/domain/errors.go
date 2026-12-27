package domain

import "errors"

var (
	// ErrInvalidSample indicates a sample failed input validation (e.g., empty
	// service ID, non-finite values, or out-of-range ratios).
	ErrInvalidSample = errors.New("invalid sample")

	// ErrEmptyWindow indicates an operation required at least one sample but
	// received an empty window.
	ErrEmptyWindow = errors.New("empty sample window")

	// ErrInvalidConfig indicates a detector or adapter configuration parameter
	// is outside its valid bounds.
	ErrInvalidConfig = errors.New("invalid detector config")
)
