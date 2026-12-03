package backend

import (
	"context"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"testing"
)

// TestModalityOfRerankHints: raw ids naming a reranker classify as rerank
// even when they would also match an embedding hint (bge-reranker-v2-m3),
// and the everyday embedders/chat models stay where they were (N1).
func TestModalityOfRerankHints(t *testing.T) {
	cases := []struct {
		raw  string
		want string
	}{
		{"qwen3-reranker-0.6b", "rerank"},
		{"Qwen/Qwen3-Reranker-8B", "rerank"},
		{"bge-reranker-v2-m3", "rerank"},
		{"bge-m3", "embedding"},
		{"multilingual-e5-large", "embedding"},
		{"qwen3:8b", "chat"},
		{"qwen3-embedding:0.6b", "embedding"},
	}
	for _, c := range cases {
		if got := ModalityOf(c.raw, Meta{}); got != c.want {
			t.Errorf("ModalityOf(%q) = %q, want %q", c.raw, got, c.want)
		}
	}
	// A rerank-shaped name wins even when the backend claims embedding
	// (Ollama's /api/show claims "embedding" for qllama/bge-reranker-v2-m3;
	// it must classify rerank and then fail the one-pair probe, not slide
	// through as an embedding card).
	if got := ModalityOf("bge-reranker-v2-m3", Meta{Capabilities: []string{"embedding", "completion"}}); got != "rerank" {
		t.Errorf("rerank name with embedding capability = %q, want rerank", got)
	}
	// Embedding claims still classify embedding for non-rerank names.
	if got := ModalityOf("some-model", Meta{Capabilities: []string{"embedding"}}); got != "embedding" {
		t.Errorf("capability-only embedding = %q, want embedding", got)
	}
}

// rerankFake serves /v1/models (with owned_by) and a scripted /v1/rerank.
type rerankFake struct {
	srv      *httptest.Server
	gotBody  map[string]any
	gotAuth  string
	status   int
	response string
}

func newRerankFake(t *testing.T, modelsJSON string, status int, response string) *rerankFake {
	t.Helper()
	f := &rerankFake{gotBody: map[string]any{}, status: status, response: response}
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/models", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(modelsJSON))
	})
	mux.HandleFunc("POST /v1/rerank", func(w http.ResponseWriter, r *http.Request) {
		f.gotAuth = r.Header.Get("Authorization")
		_ = json.NewDecoder(r.Body).Decode(&f.gotBody)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(f.status)
		_, _ = w.Write([]byte(f.response))
	})
	f.srv = httptest.NewServer(mux)
	t.Cleanup(f.srv.Close)
	return f
}

func newRerankClient(t *testing.T, f *rerankFake) *openaiClient {
	t.Helper()
	c, err := New(Config{Name: "test", Kind: KindOpenAICompatible, BaseURL: f.srv.URL, APIKey: "k-test"})
	if err != nil {
		t.Fatal(err)
	}
	return c.(*openaiClient)
}

// rerankResults builds a vLLM-shaped answer from (index, score) pairs.
func rerankResults(pairs ...[2]any) string {
	results := make([]map[string]any, len(pairs))
	for i, p := range pairs {
		results[i] = map[string]any{"index": p[0], "relevance_score": p[1]}
	}
	b, _ := json.Marshal(map[string]any{
		"results": results,
		"usage":   map[string]any{"total_tokens": 123},
	})
	return string(b)
}

// TestOpenAIRerankPlacesByIndex: the backend answers out of order; the
// scores come back dense and parallel to the documents, placed by the
// result's index field. total_tokens-only usage reads as the input count
// (vLLM reports no prompt_tokens). A repeated, out-of-range or missing
// index, a count mismatch and a non-finite score are errors (N2, E2).
func TestOpenAIRerankPlacesByIndex(t *testing.T) {
	f := newRerankFake(t,
		`{"object":"list","data":[{"id":"qwen3-reranker-0.6b","owned_by":"vllm"}]}`,
		http.StatusOK, rerankResults([2]any{2, 0.3}, [2]any{0, 0.97}, [2]any{1, 0.5}))
	c := newRerankClient(t, f)
	if _, err := c.ProbeModels(context.Background()); err != nil {
		t.Fatal(err)
	}

	scores, usage, err := c.Rerank(context.Background(), "qwen3-reranker-0.6b", "q", []string{"d0", "d1", "d2"})
	if err != nil {
		t.Fatal(err)
	}
	if len(scores) != 3 || scores[0] != 0.97 || scores[1] != 0.5 || scores[2] != 0.3 {
		t.Fatalf("scores = %v, want [0.97 0.5 0.3]", scores)
	}
	if usage.InputTokens != 123 {
		t.Fatalf("usage = %+v, want InputTokens 123 (total_tokens-only)", usage)
	}
	if f.gotAuth != "Bearer k-test" {
		t.Fatalf("auth header = %q", f.gotAuth)
	}
	if q, _ := f.gotBody["query"].(string); q != "q" {
		t.Fatalf("query = %v", f.gotBody["query"])
	}

	// The response rides the request as the plain pair — no template below
	// this layer.
	docs, _ := f.gotBody["documents"].([]any)
	if len(docs) != 3 || docs[0] != "d0" {
		t.Fatalf("documents = %v", docs)
	}

	// Count mismatch.
	f.response = rerankResults([2]any{0, 0.9}, [2]any{1, 0.1})
	if _, _, err := c.Rerank(context.Background(), "m", "q", []string{"d0", "d1", "d2"}); err == nil {
		t.Fatal("count mismatch accepted")
	}
	// Repeated index.
	f.response = rerankResults([2]any{0, 0.9}, [2]any{0, 0.1}, [2]any{1, 0.2})
	if _, _, err := c.Rerank(context.Background(), "m", "q", []string{"d0", "d1", "d2"}); err == nil {
		t.Fatal("repeated index accepted")
	}
	// Out-of-range index.
	f.response = rerankResults([2]any{0, 0.9}, [2]any{1, 0.1}, [2]any{3, 0.2})
	if _, _, err := c.Rerank(context.Background(), "m", "q", []string{"d0", "d1", "d2"}); err == nil {
		t.Fatal("out-of-range index accepted")
	}
	// Non-finite score.
	f.response = rerankResults([2]any{0, 0.9}, [2]any{1, "NaN"}, [2]any{2, 0.2})
	if _, _, err := c.Rerank(context.Background(), "m", "q", []string{"d0", "d1", "d2"}); err == nil {
		t.Fatal("NaN score accepted")
	}
	// A non-200 is an error carrying the status.
	f.status = http.StatusNotFound
	f.response = `{"error":"no such model"}`
	if _, _, err := c.Rerank(context.Background(), "m", "q", []string{"d0"}); err == nil {
		t.Fatal("non-200 accepted")
	}
}

// TestOpenAIRerankPromptTokensWin: a backend reporting both fields (the
// llama-server shape) has prompt_tokens read as the input count.
func TestOpenAIRerankPromptTokensWin(t *testing.T) {
	f := newRerankFake(t, `{"data":[{"id":"m"}]}`, http.StatusOK, `{
		"results":[{"index":0,"relevance_score":0.5}],
		"usage":{"prompt_tokens":77,"total_tokens":99}}`)
	c := newRerankClient(t, f)
	scores, usage, err := c.Rerank(context.Background(), "m", "q", []string{"d0"})
	if err != nil {
		t.Fatal(err)
	}
	if scores[0] != 0.5 {
		t.Fatalf("scores = %v", scores)
	}
	if usage.InputTokens != 77 {
		t.Fatalf("usage = %+v, want InputTokens 77 (prompt_tokens wins)", usage)
	}
	// Zero/negative prompt_tokens falls through to total_tokens.
	f.response = `{"results":[{"index":0,"relevance_score":0.5}],"usage":{"prompt_tokens":0,"total_tokens":55}}`
	if _, usage, err := c.Rerank(context.Background(), "m", "q", []string{"d0"}); err != nil || usage.InputTokens != 55 {
		t.Fatalf("usage = %+v err = %v, want 55", usage, err)
	}
	// No usage at all reads as unreported.
	f.response = `{"results":[{"index":0,"relevance_score":0.5}]}`
	if _, usage, err := c.Rerank(context.Background(), "m", "q", []string{"d0"}); err != nil || usage.InputTokens != 0 {
		t.Fatalf("usage = %+v err = %v, want unreported", usage, err)
	}
}

// TestFiniteScores: the E2 guard rejects NaN and ±Inf directly (a score
// that somehow decoded non-finite never rides toward a consumer).
func TestFiniteScores(t *testing.T) {
	if err := ValidScores("m", []float64{0.1, 0.2}); err != nil {
		t.Fatalf("finite scores rejected: %v", err)
	}
	for _, bad := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		if err := ValidScores("m", []float64{0.1, bad}); err == nil {
			t.Fatalf("non-finite score %v accepted", bad)
		}
	}
}

// TestListedOwnerHarvestsOwnedBy: the listing's owned_by lands in the
// per-model map the template rule reads; models without one read empty.
func TestListedOwnerHarvestsOwnedBy(t *testing.T) {
	f := newRerankFake(t,
		`{"object":"list","data":[{"id":"qwen3-reranker-0.6b","owned_by":"vllm"},{"id":"plain"}]}`,
		http.StatusOK, rerankResults([2]any{0, 0.9}))
	c := newRerankClient(t, f)
	if _, err := c.ProbeModels(context.Background()); err != nil {
		t.Fatal(err)
	}
	if got := c.ListedOwner("qwen3-reranker-0.6b"); got != "vllm" {
		t.Fatalf("ListedOwner = %q, want vllm", got)
	}
	if got := c.ListedOwner("plain"); got != "" {
		t.Fatalf("ListedOwner(plain) = %q, want empty", got)
	}
	if got := c.ListedOwner("absent"); got != "" {
		t.Fatalf("ListedOwner(absent) = %q, want empty", got)
	}
	var _ ListingOwner = c // the interface the template rule asserts
}
