package eval

import (
	"math"
	"testing"
)

func almostEqual(a, b, tol float64) bool {
	return math.Abs(a-b) <= tol
}

func TestEvaluateSimilarity(t *testing.T) {
	tests := []struct {
		name            string
		s1              string
		s2              string
		wantJaccard     float64
		wantLevenshtein float64
		tol             float64
	}{
		{
			name:            "identical strings",
			s1:              "Shuttle routes LLM traffic safely",
			s2:              "Shuttle routes LLM traffic safely",
			wantJaccard:     1.0,
			wantLevenshtein: 1.0,
			tol:             1e-9,
		},
		{
			name:            "both empty strings",
			s1:              "",
			s2:              "",
			wantJaccard:     1.0,
			wantLevenshtein: 1.0,
			tol:             1e-9,
		},
		{
			name:            "one empty string",
			s1:              "hello world",
			s2:              "",
			wantJaccard:     0.0,
			wantLevenshtein: 0.0,
			tol:             1e-9,
		},
		{
			name:            "completely disjoint strings",
			s1:              "alpha beta",
			s2:              "12345 67890",
			wantJaccard:     0.0,
			wantLevenshtein: 1.0 / 11.0, // only the space matches
			tol:             1e-6,
		},
		{
			name:            "partial overlap matches hand-computed values",
			s1:              "the quick brown fox",
			s2:              "the quick brown dog",
			wantJaccard:     3.0 / 5.0,
			wantLevenshtein: 17.0 / 19.0,
			tol:             1e-6,
		},
		{
			name:            "case and punctuation normalization in Jaccard",
			s1:              "Hello, world!",
			s2:              "hello world",
			wantJaccard:     1.0,
			wantLevenshtein: 1.0 - 3.0/13.0, // H->h, remove ',', remove '!'
			tol:             1e-6,
		},
		{
			name:            "unicode multi-byte runes",
			s1:              "café",
			s2:              "cafe",
			wantJaccard:     0.0,
			wantLevenshtein: 0.75,
			tol:             1e-6,
		},
		{
			name:            "identical unicode strings",
			s1:              "こんにちは 世界",
			s2:              "こんにちは 世界",
			wantJaccard:     1.0,
			wantLevenshtein: 1.0,
			tol:             1e-9,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			j, l := EvaluateSimilarity(tc.s1, tc.s2)
			if !almostEqual(j, tc.wantJaccard, tc.tol) {
				t.Errorf("Jaccard(%q, %q) = %.6f, want %.6f", tc.s1, tc.s2, j, tc.wantJaccard)
			}
			if !almostEqual(l, tc.wantLevenshtein, tc.tol) {
				t.Errorf("Levenshtein(%q, %q) = %.6f, want %.6f", tc.s1, tc.s2, l, tc.wantLevenshtein)
			}
		})
	}
}
