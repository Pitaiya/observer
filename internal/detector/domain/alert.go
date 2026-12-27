package domain

// AlertName identifies an alert emitted by the observer. Only names in the
// canonical catalog below are valid so emitted alerts match runbooks and
// downstream criticality rules.
type AlertName string

const (
	AlertUnavailable      AlertName = "unavailable"
	AlertErrorRateAnomaly AlertName = "error-rate-anomaly"
	AlertLatencyAnomaly   AlertName = "latency-anomaly"
	AlertPodHealthAnomaly AlertName = "pod-health-anomaly"
)

// IsValidAlertName reports whether name belongs to the canonical alert catalog.
func IsValidAlertName(name AlertName) bool {
	switch name {
	case AlertUnavailable, AlertErrorRateAnomaly, AlertLatencyAnomaly, AlertPodHealthAnomaly:
		return true
	default:
		return false
	}
}

// Valid reports whether a belongs to the canonical alert catalog.
func (a AlertName) Valid() bool {
	return IsValidAlertName(a)
}

// AlertState represents the lifecycle state of a service's alert evaluation.
type AlertState string

const (
	AlertStateNormal   AlertState = "normal"
	AlertStateFiring   AlertState = "firing"
	AlertStateResolved AlertState = "resolved"
)

// Valid reports whether s is a recognized alert lifecycle state.
func (s AlertState) Valid() bool {
	switch s {
	case AlertStateNormal, AlertStateFiring, AlertStateResolved:
		return true
	default:
		return false
	}
}
