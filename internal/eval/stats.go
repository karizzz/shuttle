package eval

import "math"

// gridPoints is the number of midpoint cells used to integrate over [0, 1].
// A window of 200 requests at a 1% error rate gives a posterior about 0.007 wide,
// so 2000 cells (0.0005 each) keep roughly 14 cells inside one standard deviation.
const gridPoints = 2000

// ProbCanaryWorse returns P(p_canary > p_baseline + delta | data): the posterior probability
// that the canary's true error rate exceeds the baseline's by more than delta.
// Both rates get a uniform Beta(1, 1) prior, so each posterior is
// Beta(1+errors, 1+successes). The result comes from numerical integration over a fixed
// grid, so it is deterministic for the same inputs. delta must be at least 0.
func ProbCanaryWorse(canaryErrs, canaryN, baseErrs, baseN int, delta float64) float64 {
	canaryPDF := betaPDFGrid(1+canaryErrs, 1+canaryN-canaryErrs)
	basePDF := betaPDFGrid(1+baseErrs, 1+baseN-baseErrs)

	// canaryCDF[j] is P(p_canary < j/gridPoints), the canary mass in cells before j.
	var canaryCDF [gridPoints + 1]float64
	for i := 0; i < gridPoints; i++ {
		canaryCDF[i+1] = canaryCDF[i] + canaryPDF[i]
	}

	var prob float64
	for i := 0; i < gridPoints; i++ {
		// pos is x_i + delta in grid units, where x_i is the cell midpoint.
		pos := float64(i) + 0.5 + delta*gridPoints
		var canaryAbove float64
		if pos < gridPoints {
			j := int(pos)
			cdf := canaryCDF[j] + (pos-float64(j))*(canaryCDF[j+1]-canaryCDF[j])
			canaryAbove = 1 - cdf
		}
		prob += basePDF[i] * canaryAbove
	}
	return prob
}

// cellLog and cellLog1m hold log(x) and log(1-x) at each cell midpoint, shared by every call.
var cellLog, cellLog1m = func() (l, l1m [gridPoints]float64) {
	for i := range l {
		x := (float64(i) + 0.5) / gridPoints
		l[i], l1m[i] = math.Log(x), math.Log1p(-x)
	}
	return l, l1m
}()

// betaPDFGrid returns the Beta(a, b) probability mass of each grid cell, normalized to sum to 1.
func betaPDFGrid(a, b int) [gridPoints]float64 {
	var mass [gridPoints]float64
	peak := math.Inf(-1)
	for i := range mass {
		mass[i] = float64(a-1)*cellLog[i] + float64(b-1)*cellLog1m[i]
		peak = math.Max(peak, mass[i])
	}
	// Subtracting the peak log-density keeps exp from underflowing to 0 (and the total
	// to NaN after normalizing) when a+b reaches the thousands.
	var total float64
	for i := range mass {
		mass[i] = math.Exp(mass[i] - peak)
		total += mass[i]
	}
	for i := range mass {
		mass[i] /= total
	}
	return mass
}
