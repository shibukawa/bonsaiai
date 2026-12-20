package speech

import (
	"regexp"
	"strings"
	"unicode"
)

// GuessLanguage is the language a text is written in by its letters, for SpeakOptions.Language
// when the caller does not say: ja for one of kana or kanji, ko for hangul, zh for Chinese
// characters without kana; "" for the others (the model's own: en). It tells scripts apart, not
// the languages of the Latin letters.
func GuessLanguage(text string) string {
	kana, han, hangul, letters := 0, 0, 0, 0
	for _, r := range text {
		switch {
		case unicode.In(r, unicode.Hiragana, unicode.Katakana):
			kana++
		case unicode.Is(unicode.Han, r):
			han++
		case unicode.Is(unicode.Hangul, r):
			hangul++
		case unicode.IsLetter(r):
			letters++
		}
	}
	switch {
	case kana > 0 && kana+han >= letters/4:
		return "ja"
	case hangul > 0 && hangul >= letters/4:
		return "ko"
	case han > 0 && han >= letters/4:
		return "zh"
	}
	return ""
}

var (
	codeBlock  = regexp.MustCompile("(?s)```.*?(```|$)")
	inlineCode = regexp.MustCompile("`([^`\n]*)`")
	image      = regexp.MustCompile(`!\[([^\]]*)\]\([^)]*\)`)
	link       = regexp.MustCompile(`\[([^\]]+)\]\([^)]*\)`)
	bareURL    = regexp.MustCompile(`https?://\S+`)
	emphasis   = regexp.MustCompile(`(\*\*|__|\*|~~)([^*_~\n]+)(\*\*|__|\*|~~)`)
	heading    = regexp.MustCompile(`(?m)^\s{0,3}#{1,6}\s+`)
	bullet     = regexp.MustCompile(`(?m)^\s*([-*+]|\d+[.)])\s+`)
	quote      = regexp.MustCompile(`(?m)^\s*>\s?`)
	tableRule  = regexp.MustCompile(`(?m)^\s*\|?[\s:|-]+\|[\s:|-]*$`)
	spaces     = regexp.MustCompile(`[ \t]+`)
	blankLines = regexp.MustCompile(`\n{2,}`)
)

// SpokenText is a chat answer as it is said: its Markdown taken out (code blocks, which are not
// read aloud, become "(code)"; links their text; emphasis, headings, bullets, quotes and table
// rules their words), so that a speech model does not say the marks.
func SpokenText(s string) string {
	s = codeBlock.ReplaceAllString(s, " (code) ")
	s = image.ReplaceAllString(s, "$1")
	s = link.ReplaceAllString(s, "$1")
	s = bareURL.ReplaceAllString(s, "")
	s = inlineCode.ReplaceAllString(s, "$1")
	for range 2 { // nested: **a *b* c**
		s = emphasis.ReplaceAllString(s, "$2")
	}
	s = tableRule.ReplaceAllString(s, "")
	s = heading.ReplaceAllString(s, "")
	s = bullet.ReplaceAllString(s, "")
	s = quote.ReplaceAllString(s, "")
	lines := strings.Split(s, "\n")
	for i, l := range lines {
		l = strings.TrimSpace(spaces.ReplaceAllString(l, " "))
		if strings.HasPrefix(l, "|") {
			// a table's row: its cells, one after another
			var cells []string
			for _, c := range strings.Split(strings.Trim(l, "|"), "|") {
				if c = strings.TrimSpace(c); c != "" {
					cells = append(cells, c)
				}
			}
			l = strings.Join(cells, ", ")
		}
		lines[i] = l
	}
	s = blankLines.ReplaceAllString(strings.Join(lines, "\n"), "\n")
	return strings.TrimSpace(s)
}
