package main

import (
	"bufio"
	"fmt"
	"log"
	"os"
	"regexp"
	"sort"
	"strings"
)

// OOVCorrector handles Out-of-Vocabulary proper-noun correction through
// text post-processing. It is the fallback layer described in gs.md
// "Solution 2": a deterministic dictionary that maps common ASR
// misrecognition patterns back to the canonical domain term.
//
// The corrector is intentionally simple and side-effect free so that it
// can be unit-tested without a running recognizer.
type OOVCorrector struct {
	// corrections maps a misrecognized surface form (lower-cased) to the
	// canonical term that should replace every occurrence.
	corrections map[string]string

	// compiled patterns keyed by the same lower-cased wrong form, so that
	// matching is case-insensitive while replacement preserves the
	// canonical casing defined in the dictionary.
	patterns map[string]*regexp.Regexp

	// stats tracks how many texts were processed and how many were
	// actually modified. It is exposed for unit tests that need to
	// assert an accuracy improvement.
	stats CorrectionStats
}

// CorrectionStats records runtime counters used to evaluate the
// effectiveness of the post-processing layer.
type CorrectionStats struct {
	TotalProcessed int // number of calls to Correct
	TotalCorrected int // number of calls that produced a different string
}

// NewOOVCorrector builds an empty corrector when dictPath is empty, or
// loads the mappings from the given file otherwise.
//
// Dictionary file format (one entry per line):
//
//	# lines starting with '#' are comments
//	wrong=>correct
//	ws二二=>WSL2
//
// Leading/trailing whitespace around both sides is trimmed. Invalid
// lines are skipped with a warning log entry instead of aborting the
// whole load, so a single typo cannot take the whole recognizer down.
func NewOOVCorrector(dictPath string) (*OOVCorrector, error) {
	c := &OOVCorrector{
		corrections: make(map[string]string),
		patterns:    make(map[string]*regexp.Regexp),
	}
	if dictPath == "" {
		return c, nil
	}
	if err := c.LoadFile(dictPath); err != nil {
		return nil, err
	}
	return c, nil
}

// LoadFile reads additional correction entries from dictPath and merges
// them into the existing dictionary. Duplicate keys are overwritten.
func (c *OOVCorrector) LoadFile(dictPath string) error {
	f, err := os.Open(dictPath)
	if err != nil {
		return fmt.Errorf("open correction dict %q: %w", dictPath, err)
	}
	defer func() {
		if cerr := f.Close(); cerr != nil {
			log.Printf("close correction dict %q: %v", dictPath, cerr)
		}
	}()

	scanner := bufio.NewScanner(f)
	// Allow long lines (e.g. full-sentence corrections).
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	lineNo := 0
	loaded := 0
	for scanner.Scan() {
		lineNo++
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		wrong, correct, ok := parseDictLine(line)
		if !ok {
			log.Printf("skip invalid correction dict entry at %s:%d: %q", dictPath, lineNo, line)
			continue
		}
		if err := c.Add(wrong, correct); err != nil {
			log.Printf("skip %s:%d: %v", dictPath, lineNo, err)
			continue
		}
		loaded++
	}
	if err := scanner.Err(); err != nil {
		return fmt.Errorf("scan correction dict %q: %w", dictPath, err)
	}
	log.Printf("Loaded %d OOV correction entries from %s", loaded, dictPath)
	return nil
}

// parseDictLine extracts the (wrong, correct) pair from a single line.
// It supports both "=>" and "|" as separators to stay forgiving.
func parseDictLine(line string) (wrong, correct string, ok bool) {
	sep := "=>"
	idx := strings.Index(line, sep)
	if idx < 0 {
		sep = "|"
		idx = strings.Index(line, sep)
	}
	if idx < 0 {
		return "", "", false
	}
	wrong = strings.TrimSpace(line[:idx])
	correct = strings.TrimSpace(line[idx+len(sep):])
	if wrong == "" || correct == "" {
		return "", "", false
	}
	return wrong, correct, true
}

// Add registers a single correction entry. The wrong form is compiled
// into a case-insensitive regular expression so that later replacements
// can match regardless of the casing produced by the ASR model.
func (c *OOVCorrector) Add(wrong, correct string) error {
	if wrong == "" || correct == "" {
		return fmt.Errorf("empty correction entry: wrong=%q correct=%q", wrong, correct)
	}
	key := strings.ToLower(wrong)
	pattern, err := regexp.Compile("(?i)" + regexp.QuoteMeta(wrong))
	if err != nil {
		return fmt.Errorf("compile pattern for %q: %w", wrong, err)
	}
	c.corrections[key] = correct
	c.patterns[key] = pattern
	return nil
}

// Size returns the number of registered correction entries.
func (c *OOVCorrector) Size() int { return len(c.corrections) }

// Stats returns a snapshot of the correction statistics.
func (c *OOVCorrector) Stats() CorrectionStats { return c.stats }

// mergeHotwords appends every non-empty, non-comment line from src to
// dst, deduplicating against lines already present in dst. It is used
// to fold user-supplied term files (e.g. my-terms.txt) into the
// canonical hotwords.txt at startup so the sherpa-onnx decoder sees
// a single consolidated list.
//
// Both paths are opened read-only for input; dst is rewritten in
// place via an atomic temp-file rename so a crash mid-merge never
// leaves the user with a truncated hotwords file.
func mergeHotwords(dst, src string) error {
	inDst, err := os.Open(dst)
	if err != nil {
		return fmt.Errorf("open dst %q: %w", dst, err)
	}
	existing, err := readNonEmptyLines(inDst)
	_ = inDst.Close()
	if err != nil {
		return fmt.Errorf("read dst %q: %w", dst, err)
	}

	inSrc, err := os.Open(src)
	if err != nil {
		return fmt.Errorf("open src %q: %w", src, err)
	}
	extra, err := readNonEmptyLines(inSrc)
	_ = inSrc.Close()
	if err != nil {
		return fmt.Errorf("read src %q: %w", src, err)
	}

	seen := make(map[string]bool, len(existing))
	for _, line := range existing {
		seen[line] = true
	}
	added := 0
	for _, line := range extra {
		if seen[line] {
			continue
		}
		existing = append(existing, line)
		seen[line] = true
		added++
	}
	if added == 0 {
		log.Printf("mergeHotwords: no new terms from %s (all already present)", src)
		return nil
	}

	// Write atomically: tmp file in the same dir, then rename. Same
	// directory guarantees rename is atomic on POSIX filesystems.
	tmp := dst + ".tmp"
	out, err := os.Create(tmp)
	if err != nil {
		return fmt.Errorf("create tmp %q: %w", tmp, err)
	}
	for _, line := range existing {
		if _, err := fmt.Fprintln(out, line); err != nil {
			_ = out.Close()
			_ = os.Remove(tmp)
			return fmt.Errorf("write tmp %q: %w", tmp, err)
		}
	}
	if err := out.Close(); err != nil {
		_ = os.Remove(tmp)
		return fmt.Errorf("close tmp %q: %w", tmp, err)
	}
	if err := os.Rename(tmp, dst); err != nil {
		_ = os.Remove(tmp)
		return fmt.Errorf("rename tmp -> %q: %w", dst, err)
	}
	log.Printf("mergeHotwords: appended %d new terms from %s into %s", added, src, dst)
	return nil
}

// readNonEmptyLines returns the trimmed, non-comment, non-empty lines
// from r, preserving order. Comments are lines whose first non-whitespace
// character is '#'.
func readNonEmptyLines(r *os.File) ([]string, error) {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	var out []string
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		out = append(out, line)
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	return out, nil
}

// Correct applies every registered correction to text in a single pass
// per pattern. Matching is case-insensitive; the replacement always uses
// the canonical form stored in the dictionary, which is what makes the
// output deterministic and testable.
//
// Patterns are applied in order of decreasing wrong-form length so that
// more specific entries (e.g. "ws二二") always win over shorter
// prefixes (e.g. "ws二"). Without this ordering, "ws二二" could be
// partially consumed by the "ws二" rule and leave a stray "二" behind.
//
// The function never returns an empty string for a non-empty input: it
// only rewrites substrings, it never deletes them wholesale.
func (c *OOVCorrector) Correct(text string) string {
	c.stats.TotalProcessed++
	if text == "" || len(c.corrections) == 0 {
		return text
	}
	// Build a length-descending list of keys once per call. The dict
	// is typically tiny (tens of entries) so the per-call cost is
	// negligible compared to running the regex engine.
	keys := make([]string, 0, len(c.corrections))
	for k := range c.corrections {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		// Longer wrong form first; tie-break alphabetically for
		// deterministic output across map-iteration orders.
		ki, kj := keys[i], keys[j]
		if len(ki) != len(kj) {
			return len(ki) > len(kj)
		}
		return ki < kj
	})

	out := text
	for _, key := range keys {
		pattern := c.patterns[key]
		if pattern == nil {
			continue
		}
		if pattern.MatchString(out) {
			out = pattern.ReplaceAllString(out, c.corrections[key])
		}
	}
	if out != text {
		c.stats.TotalCorrected++
		log.Printf("OOV corrected: %q -> %q", text, out)
	}
	return out
}
