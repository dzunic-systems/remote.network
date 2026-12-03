package serve

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"remote.network/node/internal/backend"
	"remote.network/node/wire"
)

// rerankScripted is a scripted backend.Client that reranks: it records the
// pair it was handed (the template assertions read it) and answers what
// owner/scores say. ListingOwner lets the auto template rule see an
// owned_by without a real listing.
type rerankScripted struct {
	owner  string
	scores []float64
	usage  backend.Usage
	err    error
	block  chan struct{} // non-nil: hold the rerank until closed

	gotModel string
	gotQuery string
	gotDocs  []string
}

func (f *rerankScripted) ProbeModels(context.Context) ([]string, error) { return nil, nil }

func (f *rerankScripted) StreamChat(context.Context, backend.ChatRequest, func(backend.Delta) error) error {
	return errors.New("no chat in this test")
}

func (f *rerankScripted) Rerank(ctx context.Context, model, query string, documents []string) ([]float64, backend.Usage, error) {
	f.gotModel, f.gotQuery, f.gotDocs = model, query, documents
	if f.block != nil {
		select {
		case <-f.block:
		case <-ctx.Done():
			return nil, backend.Usage{}, ctx.Err()
		}
	}
	if f.err != nil {
		return nil, backend.Usage{}, f.err
	}
	return f.scores, f.usage, nil
}

func (f *rerankScripted) ListedOwner(model string) string { return f.owner }

// The template constants, written out here independently of serve.go — a
// later edit to the constants fails this comparison (N3).
const (
	testQwen3Prefix = "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n"
	testQwen3Instr  = "Given a web search query, retrieve relevant passages that answer the query"
	testQwen3Suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
)

// rerankRuntime builds a hand-rolled Runtime over one scripted reranker:
// the legacy single-backend view (Backends empty) keeps the test focused
// on the card resolution and the template rule.
func rerankRuntime(t *testing.T, fb *rerankScripted, rawID, template string) *Runtime {
	t.Helper()
	rt := &Runtime{
		Client: fb,
		sem:    make(chan struct{}, 2),
		log:    slog.New(slog.NewTextHandler(io.Discard, nil)),
		Models: []ServedModel{
			{ModelID: "qwen/qwen3-reranker-0.6b", RawID: rawID, Modality: wire.ModalityRerank, State: "ready", BackendID: "b1"},
		},
	}
	rt.opts.RerankTemplate = template
	return rt
}

// TestHandleRerankTemplateRule pins the D5 wrap rule: qwen3-reranker raw id
// + owned_by vllm wraps EXACTLY the published prompt; llamacpp (llama-server
// applies its GGUF's template) and non-qwen3 models get the plain pair; the
// qwen3/none overrides beat the rule.
func TestHandleRerankTemplateRule(t *testing.T) {
	ctx := context.Background()
	const q, d = "find storage rules", "passage text"

	cases := []struct {
		name     string
		rawID    string
		owner    string
		template string
		wrap     bool
	}{
		{"qwen3 on vllm wraps", "Qwen/Qwen3-Reranker-0.6B", "vllm", "", true},
		{"qwen3 on llamacpp stays plain", "Qwen/Qwen3-Reranker-0.6B", "llamacpp", "", false},
		{"bge stays plain", "bge-reranker-v2-m3", "vllm", "", false},
		{"qwen3 override wraps bge", "bge-reranker-v2-m3", "vllm", "qwen3", true},
		{"none override unwraps qwen3", "Qwen/Qwen3-Reranker-0.6B", "vllm", "none", false},
		{"auto spelled out", "Qwen/Qwen3-Reranker-0.6B", "vllm", "auto", true},
		{"unknown owner stays plain", "qwen3-reranker-8b", "", "", false},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			fb := &rerankScripted{owner: c.owner, scores: []float64{0.9}, usage: backend.Usage{InputTokens: 42}}
			rt := rerankRuntime(t, fb, c.rawID, c.template)

			done, err := rt.HandleRerank(ctx, wire.RerankRequestData{
				Model: "qwen/qwen3-reranker-0.6b", Query: q, Documents: []string{d},
			})
			if err != nil {
				t.Fatal(err)
			}
			if len(done.Scores) != 1 || done.Scores[0] != 0.9 || done.InputTokens != 42 {
				t.Fatalf("done = %+v", done)
			}
			if fb.gotModel != c.rawID {
				t.Fatalf("backend saw model %q, want raw %q", fb.gotModel, c.rawID)
			}
			if !c.wrap {
				if fb.gotQuery != q || len(fb.gotDocs) != 1 || fb.gotDocs[0] != d {
					t.Fatalf("expected the plain pair, got query %q docs %v", fb.gotQuery, fb.gotDocs)
				}
				return
			}
			wantQ := testQwen3Prefix + "<Instruct>: " + testQwen3Instr + "\n<Query>: " + q + "\n"
			wantD := "<Document>: " + d + testQwen3Suffix
			if fb.gotQuery != wantQ {
				t.Fatalf("wrapped query mismatch:\n got %q\nwant %q", fb.gotQuery, wantQ)
			}
			if len(fb.gotDocs) != 1 || fb.gotDocs[0] != wantD {
				t.Fatalf("wrapped doc mismatch: got %q want %q", fb.gotDocs, wantD)
			}
		})
	}
}

// TestHandleRerankRefusals covers N5: a non-rerank card, 0 and >64
// documents, an empty query, and a backend that cannot rerank are refused;
// a busy backend returns wire.ErrBusy AND notes the refusal.
func TestHandleRerankRefusals(t *testing.T) {
	ctx := context.Background()

	fb := &rerankScripted{scores: []float64{0.9}}
	rt := rerankRuntime(t, fb, "Qwen/Qwen3-Reranker-0.6B", "")

	// Non-rerank card.
	rt.Models[0].Modality = wire.ModalityChat
	if _, err := rt.HandleRerank(ctx, wire.RerankRequestData{Model: "qwen/qwen3-reranker-0.6b", Query: "q", Documents: []string{"d"}}); err == nil {
		t.Fatal("chat card accepted by HandleRerank")
	}
	rt.Models[0].Modality = wire.ModalityRerank

	// 0 documents, 65 documents, empty query.
	if _, err := rt.HandleRerank(ctx, wire.RerankRequestData{Model: "qwen/qwen3-reranker-0.6b", Query: "q"}); err == nil {
		t.Fatal("zero documents accepted")
	}
	big := make([]string, wire.RerankWireMax+1)
	if _, err := rt.HandleRerank(ctx, wire.RerankRequestData{Model: "qwen/qwen3-reranker-0.6b", Query: "q", Documents: big}); err == nil {
		t.Fatal("65 documents accepted")
	}
	if _, err := rt.HandleRerank(ctx, wire.RerankRequestData{Model: "qwen/qwen3-reranker-0.6b", Documents: []string{"d"}}); err == nil {
		t.Fatal("empty query accepted")
	}
	// Unknown model.
	if _, err := rt.HandleRerank(ctx, wire.RerankRequestData{Model: "nope", Query: "q", Documents: []string{"d"}}); err == nil {
		t.Fatal("unknown model accepted")
	}
	// Backend that cannot rerank.
	chatOnly := &fakeBackend{}
	rt2 := &Runtime{Client: chatOnly, sem: make(chan struct{}, 1),
		log:    slog.New(slog.NewTextHandler(io.Discard, nil)),
		Models: []ServedModel{{ModelID: "qwen/qwen3-reranker-0.6b", RawID: "m", Modality: wire.ModalityRerank}}}
	if _, err := rt2.HandleRerank(ctx, wire.RerankRequestData{Model: "qwen/qwen3-reranker-0.6b", Query: "q", Documents: []string{"d"}}); err == nil {
		t.Fatal("non-rerank backend accepted")
	}
	// HandleInference refuses a rerank card (D13).
	if _, err := rt.HandleInference(ctx, wire.InferenceRequestData{
		Model:    "qwen/qwen3-reranker-0.6b",
		Messages: []wire.InferenceMessage{{Role: "user", Content: "hi"}},
	}, func(wire.InferenceChunkData) error { return nil }); err == nil {
		t.Fatal("rerank card accepted by HandleInference")
	}
}

// TestHandleRerankBusyNotesRefusal: a backend at capacity answers ErrBusy
// (the router's instant-failover trigger) and the refusal lands in that
// backend's busy ring.
func TestHandleRerankBusyNotesRefusal(t *testing.T) {
	block := make(chan struct{})
	fb := &rerankScripted{scores: []float64{0.9}, block: block}
	entry := &BackendEntry{ID: "b1", sem: make(chan struct{}, 1), busy: &busyRing{}, Models: []ServedModel{
		{ModelID: "qwen/qwen3-reranker-0.6b", RawID: "Qwen/Qwen3-Reranker-0.6B", Modality: wire.ModalityRerank},
	}}
	rt := &Runtime{
		Backends: []BackendEntry{*entry},
		sem:      make(chan struct{}, 1),
		log:      slog.New(slog.NewTextHandler(io.Discard, nil)),
		Models:   entry.Models,
	}
	rt.Backends[0].Client = fb

	done := make(chan struct{})
	go func() {
		defer close(done)
		_, _ = rt.HandleRerank(context.Background(), wire.RerankRequestData{
			Model: "qwen/qwen3-reranker-0.6b", Query: "q", Documents: []string{"d"},
		})
	}()
	deadline := time.Now().Add(2 * time.Second)
	for len(rt.Backends[0].sem) == 0 {
		if time.Now().After(deadline) {
			t.Fatal("first request never took its slot")
		}
		time.Sleep(2 * time.Millisecond)
	}
	_, err := rt.HandleRerank(context.Background(), wire.RerankRequestData{
		Model: "qwen/qwen3-reranker-0.6b", Query: "q", Documents: []string{"d"},
	})
	if !errors.Is(err, wire.ErrBusy) {
		t.Fatalf("second request err = %v, want wire.ErrBusy", err)
	}
	if n := rt.Backends[0].busy.count(time.Now()); n != 1 {
		t.Fatalf("busy ring = %d, want the refusal noted", n)
	}
	close(block)
	<-done
}

// TestHandleRerankRejectsNonFiniteScores: a scripted Reranker handing back
// NaN is rejected at the node — never forwarded (E2).
func TestHandleRerankRejectsNonFiniteScores(t *testing.T) {
	fb := &rerankScripted{scores: []float64{0.9}}
	rt := rerankRuntime(t, fb, "Qwen/Qwen3-Reranker-0.6B", "")
	// Make the scripted backend answer a NaN.
	fb.scores = []float64{math.NaN()}
	_, err := rt.HandleRerank(context.Background(), wire.RerankRequestData{
		Model: "qwen/qwen3-reranker-0.6b", Query: "q", Documents: []string{"d"},
	})
	if err == nil || !strings.Contains(err.Error(), "non-finite") {
		t.Fatalf("NaN score accepted: %v", err)
	}
}

// rerankFakeOpenAI serves /v1/models plus a scripted /v1/rerank — the N4
// probe card-build path against a real openaiClient.
func rerankFakeOpenAI(t *testing.T, rerankStatus int, rerankBody string) *httptest.Server {
	t.Helper()
	mux := http.NewServeMux()
	mux.HandleFunc("GET /v1/models", func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"qwen3-reranker-0.6b","owned_by":"vllm"},{"id":"qwen3:4b"}]}`))
	})
	mux.HandleFunc("POST /v1/rerank", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Model     string   `json:"model"`
			Query     string   `json:"query"`
			Documents []string `json:"documents"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		if req.Query == "ping" && (len(req.Documents) != 1 || req.Documents[0] != "pong") {
			t.Errorf("probe pair malformed: %+v", req)
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(rerankStatus)
		_, _ = w.Write([]byte(rerankBody))
	})
	mux.HandleFunc("POST /v1/chat/completions", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = w.Write([]byte("data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\ndata: [DONE]\n\n"))
	})
	return httptest.NewServer(mux)
}

// TestRerankProbeGatesTheCard is N4: a backend answering the one-pair probe
// publishes the rerank card with State "ready" (no chat bench); a backend
// 404ing /v1/rerank leaves no rerank card at all and logs the warning.
func TestRerankProbeGatesTheCard(t *testing.T) {
	ctx := context.Background()

	var warn strings.Builder
	mkLog := func() *slog.Logger {
		return slog.New(slog.NewTextHandler(&warn, &slog.HandlerOptions{Level: slog.LevelDebug}))
	}

	// Answering backend: the card is advertised, ready without a bench.
	srv := rerankFakeOpenAI(t, http.StatusOK, `{"results":[{"index":0,"relevance_score":0.9}],"usage":{"total_tokens":9}}`)
	rt, err := Prepare(ctx, Options{
		NodeID:    testNodeID,
		Backends:  []BackendSpec{{ID: "vllm", Kind: "openai-compatible", URL: srv.URL}},
		SkipBench: true,
		Log:       mkLog(),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer rt.Close()
	var card *ServedModel
	for i := range rt.Models {
		if rt.Models[i].RawID == "qwen3-reranker-0.6b" {
			card = &rt.Models[i]
		}
	}
	if card == nil {
		t.Fatalf("rerank card missing: %+v", rt.Models)
	}
	if card.Modality != wire.ModalityRerank || card.State != "ready" {
		t.Fatalf("rerank card = modality %q state %q, want rerank/ready", card.Modality, card.State)
	}
	if card.TPS != 0 {
		t.Fatalf("rerank card benched: %+v", card)
	}
	// The card answers a dispatch (template wrapped: owned_by vllm).
	done, err := rt.HandleRerank(ctx, wire.RerankRequestData{
		Model: card.ModelID, Query: "q", Documents: []string{"d"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(done.Scores) != 1 || done.InputTokens != 9 {
		t.Fatalf("done = %+v", done)
	}

	// 404 backend: no rerank card, warning logged.
	warn.Reset()
	srv404 := rerankFakeOpenAI(t, http.StatusNotFound, `{"error":"not found"}`)
	rt404, err := Prepare(ctx, Options{
		NodeID:    testNodeID,
		Backends:  []BackendSpec{{ID: "vllm", Kind: "openai-compatible", URL: srv404.URL}},
		SkipBench: true,
		Log:       mkLog(),
	})
	if err != nil {
		t.Fatal(err)
	}
	defer rt404.Close()
	for _, m := range rt404.Models {
		if m.Modality == wire.ModalityRerank {
			t.Fatalf("rerank card published despite a 404 probe: %+v", m)
		}
	}
	if !strings.Contains(warn.String(), "rerank model skipped: backend did not answer /v1/rerank") {
		t.Fatalf("skip warning not logged: %s", warn.String())
	}
}
