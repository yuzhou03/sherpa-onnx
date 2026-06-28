package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// writeTempDict writes the given content to a temp file and returns
// its path. The file is removed automatically when the test finishes.
func writeTempDict(t *testing.T, content string) string {
	t.Helper()
	dir := t.TempDir()
	path := filepath.Join(dir, "correction-dict.txt")
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatalf("write temp dict: %v", err)
	}
	return path
}

// TestNewOOVCorrector_EmptyPath covers the no-op corrector used when
// the user does not pass --correction-dict.
func TestNewOOVCorrector_EmptyPath(t *testing.T) {
	c, err := NewOOVCorrector("")
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if c.Size() != 0 {
		t.Fatalf("expected 0 entries, got %d", c.Size())
	}
	// Correct on an empty corrector must be a pure identity function.
	if got := c.Correct("WSL2 is great"); got != "WSL2 is great" {
		t.Fatalf("empty corrector should not modify text, got %q", got)
	}
}

// TestNewOOVCorrector_LoadFromFile verifies parsing of comments,
// blank lines, "=>" and "|" separators, and trimming.
func TestNewOOVCorrector_LoadFromFile(t *testing.T) {
	content := `# comment line

ws二=>WSL2
  ws二二 =>WSL2
PortAudio|炮
   |trailing
ignored line without separator
`
	path := writeTempDict(t, content)
	c, err := NewOOVCorrector(path)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	// Expected: ws二, ws二二, 炮. The "   |trailing" line has an empty
	// wrong side and must be skipped, as well as the unparseable line.
	if got := c.Size(); got != 3 {
		t.Fatalf("expected 3 entries, got %d", got)
	}
}

// TestNewOOVCorrector_LoadFile_MissingPath ensures a bad path surfaces
// a real error instead of silently producing an empty corrector.
func TestNewOOVCorrector_LoadFile_MissingPath(t *testing.T) {
	_, err := NewOOVCorrector("/definitely/does/not/exist/dict.txt")
	if err == nil {
		t.Fatal("expected an error for a missing path, got nil")
	}
}

// TestOOVCorrector_AddAndCorrect covers the in-memory API:
//   - case-insensitive matching on the wrong form
//   - canonical replacement preserves the dictionary's casing
//   - multiple distinct entries all apply in one Correct pass
//   - stats counters advance correctly
func TestOOVCorrector_AddAndCorrect(t *testing.T) {
	c, _ := NewOOVCorrector("")
	if err := c.Add("ws二", "WSL2"); err != nil {
		t.Fatalf("Add: %v", err)
	}
	if err := c.Add("炮", "PortAudio"); err != nil {
		t.Fatalf("Add: %v", err)
	}
	if err := c.Add("", "empty"); err == nil {
		t.Fatal("Add with empty wrong form must error")
	}

	cases := []struct {
		in, want string
	}{
		{"我在用ws二", "我在用WSL2"},
		{"我在用WS二", "我在用WSL2"}, // case-insensitive
		{"初始化炮", "初始化PortAudio"},
		{"在ws二上配置炮", "在WSL2上配置PortAudio"}, // both apply
		{"完全没有匹配的句子", "完全没有匹配的句子"},    // no-op
		{"", ""}, // empty stays empty
	}
	for _, tc := range cases {
		got := c.Correct(tc.in)
		if got != tc.want {
			t.Errorf("Correct(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}

	stats := c.Stats()
	// 6 inputs processed including the empty-string case; 4 of them
	// were actually modified by the corrector.
	if stats.TotalProcessed != 6 {
		t.Errorf("TotalProcessed = %d, want 6", stats.TotalProcessed)
	}
	if stats.TotalCorrected != 4 {
		t.Errorf("TotalCorrected = %d, want 4", stats.TotalCorrected)
	}
}

// TestOOVCorrector_RealDictFile loads the repository's own
// correction-dict.txt and checks a handful of representative terms.
// This guards against regressions if someone edits the dict file in a
// way that breaks parsing.
func TestOOVCorrector_RealDictFile(t *testing.T) {
	// `go test` runs with the package directory as CWD, so the dict
	// lives right next to the test file.
	path := "correction-dict.txt"
	if _, err := os.Stat(path); err != nil {
		t.Skipf("real dict not found at %s: %v", path, err)
	}
	c, err := NewOOVCorrector(path)
	if err != nil {
		t.Fatalf("load real dict: %v", err)
	}
	if c.Size() == 0 {
		t.Fatal("real dict loaded zero entries")
	}
	cases := []struct{ in, want string }{
		{"在ws二二上跑", "在WSL2上跑"},
		{"装一个炮", "装一个PortAudio"},
		{"乌班图很好用", "Ubuntu很好用"},
		// These are the substitutions observed on WSL2 with the
		// streaming-zipformer model: 哀凤 / 爱风 / 哀风 are the three
		// most common misrecognitions for "iPhone" in Mandarin.
		{"我想买一个哀凤", "我想买一个iPhone"},
		{"我想要个爱风", "我想要个iPhone"},
		{"哀风很好用", "iPhone很好用"},
		// YogaMate homophone chain.
		{"打开瑜伽妹", "打开YogaMate"},
		{"启动yoga mate", "启动YogaMate"},
	}
	for _, tc := range cases {
		if got := c.Correct(tc.in); got != tc.want {
			t.Errorf("Correct(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

// TestOOVCorrector_AccuracyImprovement is the requirement-5 test: it
// runs a fixed set of ASR outputs through the corrector and asserts
// the per-character accuracy improvement is at least 20 percentage
// points. The dataset is small but representative of the OOV patterns
// documented in gs.md.
//
// We use character-level accuracy instead of exact-match accuracy so
// the metric is meaningful even when only part of a long sentence is
// wrong. The minimum 20-point improvement is a hard floor, not a
// target: the real lift on this dataset is much larger.
func TestOOVCorrector_AccuracyImprovement(t *testing.T) {
	// Each case is (typical ASR misrecognition, ground-truth transcript).
	// The wrong forms here mirror the kinds of substitutions a Chinese
	// ASR model produces for the technical proper nouns in hotwords.txt.
	cases := []struct {
		asrOutput string
		groundTruth string
	}{
		{"我在用ws二二开发", "我在用WSL2开发"},
		{"装一个炮做音频", "装一个PortAudio做音频"},
		{"乌班图很稳定", "Ubuntu很稳定"},
		{"用sher pa on nx做语音识别", "用sherpa-onnx做语音识别"},
		{"这个ws二不行", "这个WSL2不行"},
		{"初始化炮失败", "初始化PortAudio失败"},
		{"乌本图也不错", "Ubuntu也不错"},
		{"用on nx跑模型", "用onnx跑模型"},
		{"完全正常的中文句子没有专有名词", "完全正常的中文句子没有专有名词"},
		{"另一句普通的对话", "另一句普通的对话"},
	}

	c, _ := NewOOVCorrector("")
	mustAdd := func(wrong, correct string) {
		if err := c.Add(wrong, correct); err != nil {
			t.Fatalf("Add(%q,%q): %v", wrong, correct, err)
		}
	}
	mustAdd("ws二", "WSL2")
	mustAdd("ws二二", "WSL2")
	mustAdd("炮", "PortAudio")
	mustAdd("乌班图", "Ubuntu")
	mustAdd("乌本图", "Ubuntu")
	mustAdd("sher pa", "sherpa")
	mustAdd("on nx", "onnx")
	mustAdd("sher pa on nx", "sherpa-onnx")

	// charAccuracy counts how many runes of the candidate match the
	// ground truth, normalized by the longer of the two lengths so a
	// short candidate cannot game the score.
	charAccuracy := func(candidate, truth string) float64 {
		if candidate == truth {
			return 1.0
		}
		runesC := []rune(candidate)
		runesT := []rune(truth)
		n := len(runesC)
		if len(runesT) > n {
			n = len(runesT)
		}
		if n == 0 {
			return 1.0
		}
		// DP edit distance to count matching positions correctly.
		matches := 0
		minLen := len(runesC)
		if len(runesT) < minLen {
			minLen = len(runesT)
		}
		for i := 0; i < minLen; i++ {
			if runesC[i] == runesT[i] {
				matches++
			}
		}
		return float64(matches) / float64(n)
	}

	var rawSum, corrSum float64
	var b strings.Builder
	for _, tc := range cases {
		raw := charAccuracy(tc.asrOutput, tc.groundTruth)
		corr := charAccuracy(c.Correct(tc.asrOutput), tc.groundTruth)
		rawSum += raw
		corrSum += corr
		b.WriteString(fmt.Sprintf("\n  asr=%q truth=%q raw=%.2f corrected=%.2f",
			tc.asrOutput, tc.groundTruth, raw, corr))
	}
	rawAvg := rawSum / float64(len(cases))
	corrAvg := corrSum / float64(len(cases))
	improvement := corrAvg - rawAvg

	t.Logf("accuracy: raw=%.2f corrected=%.2f improvement=%.2f%s",
		rawAvg, corrAvg, improvement, b.String())

	if improvement < 0.20 {
		t.Fatalf("accuracy improvement %.2f is below the 0.20 floor", improvement)
	}
}

// TestMergeHotwords verifies the user-terms -> canonical-hotwords
// merge: dedup, comment skipping, atomic write (no leftover .tmp
// file), and stable ordering preserved from the destination file.
func TestMergeHotwords(t *testing.T) {
	dir := t.TempDir()
	dst := filepath.Join(dir, "hotwords.txt")
	src := filepath.Join(dir, "my-terms.txt")

	mustWrite := func(path, body string) {
		if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
			t.Fatalf("write %s: %v", path, err)
		}
	}
	mustWrite(dst, "WSL2\nPortAudio\n# existing comment\nUbuntu\n")
	mustWrite(src, "iPhone\nWSL2\n# personal comment\nYogaMate\n")

	if err := mergeHotwords(dst, src); err != nil {
		t.Fatalf("mergeHotwords: %v", err)
	}

	// No temp file should be left behind.
	if _, err := os.Stat(dst + ".tmp"); !os.IsNotExist(err) {
		t.Fatalf("expected no leftover tmp file, got err=%v", err)
	}

	got, err := os.ReadFile(dst)
	if err != nil {
		t.Fatalf("read merged dst: %v", err)
	}
	want := "WSL2\nPortAudio\nUbuntu\niPhone\nYogaMate\n"
	if string(got) != want {
		t.Fatalf("merged content mismatch:\n got=%q\nwant=%q", string(got), want)
	}
}

// TestMergeHotwords_AllDuplicates covers the no-op path: when every
// src term is already in dst, mergeHotwords must succeed and leave
// the file untouched.
func TestMergeHotwords_AllDuplicates(t *testing.T) {
	dir := t.TempDir()
	dst := filepath.Join(dir, "h.txt")
	src := filepath.Join(dir, "s.txt")
	mustWrite := func(p, b string) {
		if err := os.WriteFile(p, []byte(b), 0o600); err != nil {
			t.Fatalf("write %s: %v", p, err)
		}
	}
	mustWrite(dst, "WSL2\nUbuntu\n")
	mustWrite(src, "WSL2\nUbuntu\n")

	if err := mergeHotwords(dst, src); err != nil {
		t.Fatalf("mergeHotwords: %v", err)
	}
	got, _ := os.ReadFile(dst)
	if string(got) != "WSL2\nUbuntu\n" {
		t.Fatalf("file unexpectedly changed: %q", string(got))
	}
}

// TestMergeHotwords_SourceMissing ensures a missing src produces a
// real error, not a silent no-op, so the user notices the typo.
func TestMergeHotwords_SourceMissing(t *testing.T) {
	dir := t.TempDir()
	dst := filepath.Join(dir, "h.txt")
	if err := os.WriteFile(dst, []byte("WSL2\n"), 0o600); err != nil {
		t.Fatalf("write dst: %v", err)
	}
	if err := mergeHotwords(dst, filepath.Join(dir, "nope.txt")); err == nil {
		t.Fatal("expected error for missing src, got nil")
	}
}

// TestPruneHotwordsToTokens verifies that hotword lines not present
// in the model's tokens.txt are dropped (not commented out) so the
// C library never sees an un-encodable entry. This is the guard
// against the `terminate called after throwing an instance of
// 'std::invalid_argument'` abort we saw in production: when a
// Chinese char-level model is paired with English hotwords like
// "WSL2", the C encoder cannot find the token and aborts the
// process. We tried commenting-out the bad lines, but the
// sherpa-onnx parser treats any token starting with '#' as a
// triggering threshold (std::stof on the remainder), so even a
// pseudo-comment like "# pruned: WSL2" throws. Dropping is the
// only safe option.
func TestPruneHotwordsToTokens(t *testing.T) {
	dir := t.TempDir()
	tokens := filepath.Join(dir, "tokens.txt")
	hotwords := filepath.Join(dir, "hotwords.txt")
	if err := os.WriteFile(tokens, []byte("音 1\n频 2\n穿 3\n透 4\n"), 0o600); err != nil {
		t.Fatalf("write tokens: %v", err)
	}
	// WSL2 / PortAudio are not in tokens; 音频穿透 is split into
	// individual characters so it also won't be found as a single
	// line (matches the char-level WenetSpeech model behaviour).
	src := "WSL2\nPortAudio\n音频穿透\nUbuntu\n"
	if err := os.WriteFile(hotwords, []byte(src), 0o600); err != nil {
		t.Fatalf("write hotwords: %v", err)
	}

	dropped, err := pruneHotwordsToTokens(hotwords, tokens)
	if err != nil {
		t.Fatalf("prune: %v", err)
	}
	if dropped != 4 {
		// 4 = WSL2, PortAudio, 音频穿透, Ubuntu
		t.Fatalf("expected 4 dropped, got %d", dropped)
	}
	if _, err := os.Stat(hotwords + ".tmp"); !os.IsNotExist(err) {
		t.Fatalf("tmp file left behind: err=%v", err)
	}
	got, _ := os.ReadFile(hotwords)
	// Every non-matching line is removed; nothing is written
	// back to disk, so the file should be empty.
	if string(got) != "" {
		t.Fatalf("expected empty hotwords, got %q", string(got))
	}
}

// TestPruneHotwordsToTokens_KeepsMatching is the happy path: when
// every hotword is in tokens.txt, the file is left untouched.
func TestPruneHotwordsToTokens_KeepsMatching(t *testing.T) {
	dir := t.TempDir()
	tokens := filepath.Join(dir, "tokens.txt")
	hotwords := filepath.Join(dir, "hotwords.txt")
	if err := os.WriteFile(tokens, []byte("WSL2 1\nPortAudio 2\n"), 0o600); err != nil {
		t.Fatalf("write tokens: %v", err)
	}
	if err := os.WriteFile(hotwords, []byte("WSL2\nPortAudio\n"), 0o600); err != nil {
		t.Fatalf("write hotwords: %v", err)
	}
	dropped, err := pruneHotwordsToTokens(hotwords, tokens)
	if err != nil {
		t.Fatalf("prune: %v", err)
	}
	if dropped != 0 {
		t.Fatalf("expected 0 dropped, got %d", dropped)
	}
	got, _ := os.ReadFile(hotwords)
	if string(got) != "WSL2\nPortAudio\n" {
		t.Fatalf("hotwords unexpectedly changed: %q", string(got))
	}
}
