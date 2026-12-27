package iforest

import (
	"math/rand/v2"

	"github.com/Pitaiya/observer/internal/detector/domain"
)

// isolationNode represents a single node inside an IsolationTree.
// Internal nodes partition points by comparing point[splitFeature] against
// splitValue. Leaf nodes store size so scoring can add the expected remaining
// path length c(size) when a subtree hits maxDepth or cannot be split further.
type isolationNode struct {
	splitFeature int
	splitValue   float64
	left         *isolationNode
	right        *isolationNode
	size         int
	isLeaf       bool
}

// IsolationTree wraps a single trained iTree root and delegates path-length
// normalization to MLMath.
type IsolationTree struct {
	root     *isolationNode
	maxDepth int
	math     *MLMath
}

// BuildIsolationTree constructs a single IsolationTree by recursively
// partitioning points with random axis-aligned cuts until each branch holds at
// most one point, cannot be split further, or reaches maxDepth.
//
// Anomalies are easier to isolate, so they tend to land in leaves much closer
// to the root than normal points.
func BuildIsolationTree(points [][domain.NumFeatures]float64, maxDepth int, rng *rand.Rand, calc *MLMath) *IsolationTree {
	if calc == nil {
		calc = NewMLMath()
	}
	return &IsolationTree{
		root:     buildIsolationNode(points, 0, maxDepth, rng),
		maxDepth: maxDepth,
		math:     calc,
	}
}

func buildIsolationNode(points [][domain.NumFeatures]float64, currentDepth, maxDepth int, rng *rand.Rand) *isolationNode {
	n := len(points)
	if n <= 1 || currentDepth >= maxDepth {
		return &isolationNode{size: n, isLeaf: true}
	}

	// Compute the bounding box across the current subset so each random split
	// lands inside the actual data range rather than wasting empty cuts.
	minValues := points[0]
	maxValues := points[0]
	for _, point := range points[1:] {
		for featureIdx := range domain.NumFeatures {
			if point[featureIdx] < minValues[featureIdx] {
				minValues[featureIdx] = point[featureIdx]
			}
			if point[featureIdx] > maxValues[featureIdx] {
				maxValues[featureIdx] = point[featureIdx]
			}
		}
	}

	// Only consider features with non-zero spread so constant dimensions never
	// produce degenerate splits. If every feature is constant (all points are
	// identical), stop and return a leaf.
	var variableFeatures [domain.NumFeatures]int
	variableCount := 0
	for featureIdx := range domain.NumFeatures {
		if minValues[featureIdx] < maxValues[featureIdx] {
			variableFeatures[variableCount] = featureIdx
			variableCount++
		}
	}
	if variableCount == 0 {
		return &isolationNode{size: n, isLeaf: true}
	}

	splitFeature := variableFeatures[rng.IntN(variableCount)]
	splitValue := minValues[splitFeature] + rng.Float64()*(maxValues[splitFeature]-minValues[splitFeature])

	left := make([][domain.NumFeatures]float64, 0, n/2)
	right := make([][domain.NumFeatures]float64, 0, n/2)
	for _, point := range points {
		if point[splitFeature] < splitValue {
			left = append(left, point)
		} else {
			right = append(right, point)
		}
	}

	// Guard against floating-point rounding placing every point on one side
	// (e.g., when splitValue rounds down to minValues[splitFeature]).
	if len(left) == 0 || len(right) == 0 {
		return &isolationNode{size: n, isLeaf: true}
	}

	return &isolationNode{
		splitFeature: splitFeature,
		splitValue:   splitValue,
		left:         buildIsolationNode(left, currentDepth+1, maxDepth, rng),
		right:        buildIsolationNode(right, currentDepth+1, maxDepth, rng),
		size:         n,
	}
}

// PathLength computes h(x), the number of edges traversed by point from the
// root down to a leaf, plus the expected path adjustment c(size) at the leaf.
func (t *IsolationTree) PathLength(point [domain.NumFeatures]float64) float64 {
	return t.nodePathLength(t.root, point, 0)
}

func (t *IsolationTree) nodePathLength(node *isolationNode, point [domain.NumFeatures]float64, currentDepth int) float64 {
	if node == nil {
		return float64(currentDepth)
	}
	if node.isLeaf {
		return float64(currentDepth) + t.math.ExpectedPathLength(node.size)
	}
	if point[node.splitFeature] < node.splitValue {
		return t.nodePathLength(node.left, point, currentDepth+1)
	}
	return t.nodePathLength(node.right, point, currentDepth+1)
}
