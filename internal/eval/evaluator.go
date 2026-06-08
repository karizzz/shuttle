package eval

import (
	"strings"
)

// EvaluateSimilarity computes similarity scores between two strings.
// It returns Jaccard token similarity and Levenshtein-based similarity (both mapped to 0.0 - 1.0 scale).
func EvaluateSimilarity(s1, s2 string) (jaccard float64, levenshtein float64) {
	jaccard = computeJaccard(s1, s2)
	levenshtein = computeLevenshteinSimilarity(s1, s2)
	return jaccard, levenshtein
}

// computeJaccard calculates the set-based token overlap.
func computeJaccard(s1, s2 string) float64 {
	w1 := tokenize(s1)
	w2 := tokenize(s2)

	if len(w1) == 0 && len(w2) == 0 {
		return 1.0
	}
	if len(w1) == 0 || len(w2) == 0 {
		return 0.0
	}

	intersection := 0

	for token := range w1 {
		if w2[token] {
			intersection++
		}
	}

	union := len(w1) + len(w2) - intersection
	if union == 0 {
		return 0.0
	}

	return float64(intersection) / float64(union)
}

// tokenize splits a string into lowercase unique tokens (words).
func tokenize(s string) map[string]bool {
	tokens := make(map[string]bool)
	words := strings.Fields(strings.ToLower(s))
	for _, w := range words {
		// Clean punctuation briefly
		w = strings.Trim(w, ".,!?;:\"'()[]{}")
		if len(w) > 0 {
			tokens[w] = true
		}
	}
	return tokens
}

// computeLevenshteinSimilarity calculates character-level edit distance.
// Returns a similarity score in [0.0, 1.0], where 1.0 is identical.
func computeLevenshteinSimilarity(s1, s2 string) float64 {
	if s1 == s2 {
		return 1.0
	}
	if len(s1) == 0 || len(s2) == 0 {
		return 0.0
	}

	// Optimize space for Levenshtein distance
	// Standard matrix size is len(s1)+1 x len(s2)+1. We use a single row optimization (rolling array).
	r1 := []rune(s1)
	r2 := []rune(s2)

	len1 := len(r1)
	len2 := len(r2)

	// Keep len1 <= len2 to save memory
	if len1 > len2 {
		r1, r2 = r2, r1
		len1, len2 = len2, len1
	}

	row := make([]int, len1+1)
	for i := 0; i <= len1; i++ {
		row[i] = i
	}

	for i := 1; i <= len2; i++ {
		prev := i
		for j := 1; j <= len1; j++ {
			val := row[j-1] // substitution cost
			if r1[j-1] != r2[i-1] {
				val = min(row[j-1]+1, min(row[j]+1, prev+1))
			}
			row[j-1] = prev
			prev = val
		}
		row[len1] = prev
	}

	distance := row[len1]
	
	// Since we ensure len1 <= len2 above to save memory, len2 is guaranteed to be the max length.
	return 1.0 - (float64(distance) / float64(len2))
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}
