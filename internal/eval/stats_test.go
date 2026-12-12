package eval

import (
	"math"
	"testing"
)

// betaFn is the Beta function B(a, b) for positive integer arguments.
func betaFn(a, b int) float64 {
	la, _ := math.Lgamma(float64(a))
	lb, _ := math.Lgamma(float64(b))
	lab, _ := math.Lgamma(float64(a + b))
	return math.Exp(la + lb - lab)
}

// exactProbBGreater returns P(B > A) for B ~ Beta(alphaB, betaB) and A ~ Beta(alphaA, betaA)
// with integer parameters, using Evan Miller's closed form for Bayesian A/B tests.
func exactProbBGreater(alphaA, betaA, alphaB, betaB int) float64 {
	var sum float64
	for i := 0; i < alphaB; i++ {
		sum += betaFn(alphaA+i, betaA+betaB) / (float64(betaB+i) * betaFn(1+i, betaB) * betaFn(alphaA, betaA))
	}
	return sum
}

func TestProbCanaryWorse(t *testing.T) {
	tests := []struct {
		name                                 string
		canaryErrs, canaryN, baseErrs, baseN int
		delta                                float64
		want                                 float64
		tol                                  float64
	}{
		// No data: both posteriors are uniform, so P(X > Y + d) = (1-d)^2 / 2.
		{name: "no data, delta 0.02", delta: 0.02, want: 0.98 * 0.98 / 2, tol: 1e-3},
		{name: "no data, delta 0", delta: 0, want: 0.5, tol: 1e-3},
		// One canary error vs no data: X ~ Beta(2,1), Y ~ Beta(1,1), P(X > Y + d) = 2/3 - d + d^3/3.
		{name: "one canary error, delta 0.02", canaryErrs: 1, canaryN: 1, delta: 0.02, want: 2.0/3 - 0.02 + 0.02*0.02*0.02/3, tol: 1e-3},
		// Identical data on both sides is a coin flip at delta 0.
		{name: "identical data, delta 0", canaryErrs: 10, canaryN: 200, baseErrs: 10, baseN: 200, delta: 0, want: 0.5, tol: 1e-3},
		// Closed-form references for peaked posteriors (delta 0).
		{name: "canary 10/200 vs baseline 5/200", canaryErrs: 10, canaryN: 200, baseErrs: 5, baseN: 200,
			want: exactProbBGreater(1+5, 1+195, 1+10, 1+190), tol: 2e-3},
		{name: "canary 3/200 vs baseline 6/200", canaryErrs: 3, canaryN: 200, baseErrs: 6, baseN: 200,
			want: exactProbBGreater(1+6, 1+194, 1+3, 1+197), tol: 2e-3},
		{name: "canary 0/50 vs baseline 1/400", canaryErrs: 0, canaryN: 50, baseErrs: 1, baseN: 400,
			want: exactProbBGreater(1+1, 1+399, 1+0, 1+50), tol: 2e-3},
		// Clear regression and clear improvement.
		{name: "canary 60/200 vs baseline 5/200", canaryErrs: 60, canaryN: 200, baseErrs: 5, baseN: 200, delta: 0.02, want: 1, tol: 1e-6},
		{name: "canary 0/200 vs baseline 40/200", canaryErrs: 0, canaryN: 200, baseErrs: 40, baseN: 200, delta: 0.02, want: 0, tol: 1e-6},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := ProbCanaryWorse(tc.canaryErrs, tc.canaryN, tc.baseErrs, tc.baseN, tc.delta)
			if math.Abs(got-tc.want) > tc.tol {
				t.Errorf("ProbCanaryWorse() = %.6f, want %.6f (±%g)", got, tc.want, tc.tol)
			}
		})
	}
}

func TestProbCanaryWorse_LargeSamplesStayFinite(t *testing.T) {
	// Seven pooled peers of 200 requests each: a+b is above 1400, where unscaled densities underflow to 0.
	got := ProbCanaryWorse(20, 200, 70, 1400, 0.02)
	if math.IsNaN(got) || got < 0 || got > 1 {
		t.Fatalf("ProbCanaryWorse() = %v, want a probability in [0, 1]", got)
	}
}

func TestProbCanaryWorse_MonotonicAndMarginSensitive(t *testing.T) {
	prev := -1.0
	for errs := 0; errs <= 40; errs += 2 {
		got := ProbCanaryWorse(errs, 200, 10, 200, 0.02)
		if got < prev {
			t.Fatalf("probability fell from %.4f to %.4f as canary errors rose to %d", prev, got, errs)
		}
		prev = got
	}
	if wide, narrow := ProbCanaryWorse(14, 200, 10, 200, 0.05), ProbCanaryWorse(14, 200, 10, 200, 0.0); wide >= narrow {
		t.Errorf("a larger margin must lower the probability: delta 0.05 gave %.4f, delta 0 gave %.4f", wide, narrow)
	}
}
