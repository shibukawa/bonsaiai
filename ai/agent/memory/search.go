package memory

import (
	"math"
	"sort"
	"strings"
	"unicode"
)

// Search ranks notes for a query by BM25 and returns the best k with a score above zero, the
// best first. A note and a query in two languages share no words, so they do not meet.
func Search(notes []Note, query string, k int) []Note {
	q := Terms(query)
	if len(q) == 0 || len(notes) == 0 || k <= 0 {
		return nil
	}
	docs := make([][]string, len(notes))
	df := map[string]int{}
	total := 0
	for i, n := range notes {
		docs[i] = Terms(n.Text)
		total += len(docs[i])
		seen := map[string]bool{}
		for _, t := range docs[i] {
			if !seen[t] {
				seen[t] = true
				df[t]++
			}
		}
	}
	avg := max(float64(total)/float64(len(notes)), 1)
	const k1, b = 1.2, 0.75
	uniq := map[string]bool{}
	for _, t := range q {
		uniq[t] = true
	}
	type hit struct {
		i     int
		score float64
	}
	var hits []hit
	for i, d := range docs {
		tf := map[string]int{}
		for _, t := range d {
			tf[t]++
		}
		score := 0.0
		for t := range uniq {
			f := float64(tf[t])
			if f == 0 {
				continue
			}
			idf := math.Log(1 + (float64(len(notes))-float64(df[t])+0.5)/(float64(df[t])+0.5))
			score += idf * f * (k1 + 1) / (f + k1*(1-b+b*float64(len(d))/avg))
		}
		if score > 0 {
			hits = append(hits, hit{i, score})
		}
	}
	sort.SliceStable(hits, func(a, b int) bool { return hits[a].score > hits[b].score })
	var out []Note
	for _, h := range hits[:min(k, len(hits))] {
		out = append(out, notes[h.i])
	}
	return out
}

// stop are English words too common to tell notes apart.
var stop = map[string]bool{"the": true, "a": true, "an": true, "is": true, "are": true, "to": true, "of": true,
	"in": true, "on": true, "for": true, "and": true, "or": true, "it": true, "this": true, "that": true,
	"with": true, "be": true, "do": true, "what": true, "how": true, "i": true, "you": true, "my": true, "me": true}

// Terms are the words of a text for Search: words of letters and digits in lower case, and in a
// run of Japanese or Chinese characters (no spaces between words) each pair of characters next
// to each other, or the character when it stands alone.
func Terms(s string) []string {
	var out []string
	var word, cjk []rune
	flush := func() {
		if w := string(word); len(word) > 0 && !stop[w] {
			out = append(out, w)
		}
		word = word[:0]
		switch {
		case len(cjk) == 1:
			out = append(out, string(cjk))
		case len(cjk) > 1:
			for i := 0; i+1 < len(cjk); i++ {
				out = append(out, string(cjk[i:i+2]))
			}
		}
		cjk = cjk[:0]
	}
	for _, r := range strings.ToLower(s) {
		switch {
		case unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana) || r == 'ー':
			if len(word) > 0 {
				flush()
			}
			cjk = append(cjk, r)
		case unicode.IsLetter(r) || unicode.IsDigit(r) || r == '_':
			if len(cjk) > 0 {
				flush()
			}
			word = append(word, r)
		default:
			flush()
		}
	}
	flush()
	return out
}
