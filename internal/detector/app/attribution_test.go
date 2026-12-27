package app

import (
	"testing"

	"github.com/Pitaiya/observer/internal/detector/domain"
)

func testBaseline() [][domain.NumFeatures]float64 {
	// Mean: latency=50 (std=10), error_rate=0.02 (std=0.01), request_rate=100 (std=10), pod_health=0.9 (std=0.05)
	return [][domain.NumFeatures]float64{
		{40, 0.01, 90, 0.85},
		{60, 0.03, 110, 0.95},
		{40, 0.01, 90, 0.85},
		{60, 0.03, 110, 0.95},
	}
}

func TestAttributeDominantAlertCanonicalSignals(t *testing.T) {
	baseline := testBaseline()

	tests := []struct {
		name   string
		sample domain.Sample
		want   domain.AlertName
	}{
		{
			name: "error_rate dominates",
			sample: domain.Sample{
				ServiceID:   "api",
				LatencyMS:   55,
				ErrorRate:   0.25,
				RequestRate: 100,
				PodHealth:   0.9,
			},
			want: domain.AlertErrorRateAnomaly,
		},
		{
			name: "latency_ms dominates",
			sample: domain.Sample{
				ServiceID:   "api",
				LatencyMS:   300,
				ErrorRate:   0.02,
				RequestRate: 100,
				PodHealth:   0.9,
			},
			want: domain.AlertLatencyAnomaly,
		},
		{
			name: "pod_health drop dominates",
			sample: domain.Sample{
				ServiceID:   "api",
				LatencyMS:   50,
				ErrorRate:   0.02,
				RequestRate: 100,
				PodHealth:   0.2,
			},
			want: domain.AlertPodHealthAnomaly,
		},
		{
			name: "request_rate alone never emits its own alert name",
			sample: domain.Sample{
				ServiceID:   "api",
				LatencyMS:   50,
				ErrorRate:   0.02,
				RequestRate: 10000,
				PodHealth:   0.9,
			},
			want: domain.AlertErrorRateAnomaly, // tie at 0 breaks deterministically to error-rate-anomaly
		},
		{
			name: "tie between error_rate and latency breaks to error_rate",
			sample: domain.Sample{
				ServiceID:   "api",
				LatencyMS:   70,   // +2 std
				ErrorRate:   0.04, // +2 std
				RequestRate: 100,
				PodHealth:   0.8, // -2 std
			},
			want: domain.AlertErrorRateAnomaly,
		},
		{
			name: "tie between latency and pod_health breaks to latency",
			sample: domain.Sample{
				ServiceID:   "api",
				LatencyMS:   70,   // +2 std
				ErrorRate:   0.02, // 0 std
				RequestRate: 100,
				PodHealth:   0.8, // -2 std
			},
			want: domain.AlertLatencyAnomaly,
		},
		{
			name: "zero variance baseline still attributes higher error rate",
			sample: domain.Sample{
				ServiceID:   "api",
				LatencyMS:   50,
				ErrorRate:   0.1,
				RequestRate: 100,
				PodHealth:   1.0,
			},
			want: domain.AlertErrorRateAnomaly,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			b := baseline
			if tc.name == "zero variance baseline still attributes higher error rate" {
				b = [][domain.NumFeatures]float64{{50, 0, 100, 1.0}, {50, 0, 100, 1.0}}
			}
			got := AttributeDominantAlert(tc.sample, b)
			if got != tc.want {
				t.Fatalf("AttributeDominantAlert() = %q, want %q", got, tc.want)
			}
			if !domain.IsValidAlertName(got) {
				t.Fatalf("AttributeDominantAlert() returned non-canonical alert %q", got)
			}
		})
	}
}

func TestAttributeDominantAlertEmptyBaseline(t *testing.T) {
	tests := []struct {
		name   string
		sample domain.Sample
		want   domain.AlertName
	}{
		{
			name:   "nonzero error rate",
			sample: domain.Sample{ServiceID: "api", LatencyMS: 50, ErrorRate: 0.05, PodHealth: 1.0},
			want:   domain.AlertErrorRateAnomaly,
		},
		{
			name:   "degraded pod health",
			sample: domain.Sample{ServiceID: "api", LatencyMS: 50, ErrorRate: 0, PodHealth: 0.5},
			want:   domain.AlertPodHealthAnomaly,
		},
		{
			name:   "default latency",
			sample: domain.Sample{ServiceID: "api", LatencyMS: 200, ErrorRate: 0, PodHealth: 1.0},
			want:   domain.AlertLatencyAnomaly,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := AttributeDominantAlert(tc.sample, nil)
			if got != tc.want {
				t.Fatalf("AttributeDominantAlert(empty) = %q, want %q", got, tc.want)
			}
		})
	}
}
