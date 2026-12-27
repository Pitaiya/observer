package domain

import "testing"

func TestAlertNameCatalog(t *testing.T) {
	valid := []AlertName{
		AlertUnavailable,
		AlertErrorRateAnomaly,
		AlertLatencyAnomaly,
		AlertPodHealthAnomaly,
	}
	for _, name := range valid {
		if !IsValidAlertName(name) || !name.Valid() {
			t.Errorf("expected alert %q to be valid", name)
		}
	}

	invalid := []AlertName{"", "unknown", "request-rate-anomaly", "cpu-anomaly"}
	for _, name := range invalid {
		if IsValidAlertName(name) || name.Valid() {
			t.Errorf("expected alert %q to be invalid", name)
		}
	}
}

func TestAlertStateValid(t *testing.T) {
	for _, st := range []AlertState{AlertStateNormal, AlertStateFiring, AlertStateResolved} {
		if !st.Valid() {
			t.Errorf("expected state %q to be valid", st)
		}
	}
	for _, st := range []AlertState{"", "pending", "critical"} {
		if st.Valid() {
			t.Errorf("expected state %q to be invalid", st)
		}
	}
}
