// rerank.go: the reranking surface. Optional on the Client interface like
// Embedder — anthropic-shaped backends have no rerank API and simply don't
// implement Reranker, so they can never publish a rerank card they couldn't
// answer. The consumer (router) always sends the plain query/document pair;
// any model-specific prompt template is the node's business, applied above
// this layer (serve.HandleRerank).
package backend

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
)

// Reranker is implemented by backends that can score documents against a
// query (vLLM's /v1/rerank, llama-server --reranking).
type Reranker interface {
	// Rerank returns one score per document, parallel by index, plus usage
	// if the backend reported it (InputTokens 0 = unreported).
	Rerank(ctx context.Context, model, query string, documents []string) ([]float64, Usage, error)
}

// ListingOwner reports what the backend's model listing says about a model
// — the "owned_by" field of the /v1/models objects ("vllm" on vLLM,
// "llamacpp" on llama-server). Empty = the backend names no owner.
// Implemented by openai-shaped clients; the rerank template rule reads it.
type ListingOwner interface {
	ListedOwner(model string) string
}

// oaRerankRequest is the Cohere/Jina/vLLM shape every rerank endpoint
// speaks.
type oaRerankRequest struct {
	Model     string   `json:"model"`
	Query     string   `json:"query"`
	Documents []string `json:"documents"`
}

type oaRerankResponse struct {
	Results []struct {
		Index          int     `json:"index"`
		RelevanceScore float64 `json:"relevance_score"`
	} `json:"results"`
	Usage *struct {
		PromptTokens int `json:"prompt_tokens"`
		TotalTokens  int `json:"total_tokens"`
	} `json:"usage"`
}

// Rerank calls the backend's /v1/rerank and re-orders the scores by the
// backend's index field so the result is dense and parallel to the
// documents regardless of server ordering. Count mismatches, out-of-range
// or repeated indexes, and non-finite scores are errors — the caller fails
// over instead of forwarding garbage.
func (c *openaiClient) Rerank(ctx context.Context, model, query string, documents []string) ([]float64, Usage, error) {
	body, err := json.Marshal(oaRerankRequest{Model: model, Query: query, Documents: documents})
	if err != nil {
		return nil, Usage{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		c.cfg.BaseURL+"/v1/rerank", bytes.NewReader(body))
	if err != nil {
		return nil, Usage{}, err
	}
	c.auth(req)
	req.Header.Set("Content-Type", "application/json")

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, Usage{}, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, Usage{}, fmt.Errorf("rerank %s %s: %s", c.cfg.BaseURL, model, httpStatus(resp))
	}
	var out oaRerankResponse
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return nil, Usage{}, err
	}
	if len(out.Results) != len(documents) {
		return nil, Usage{}, fmt.Errorf("rerank %s: %d results for %d documents", model, len(out.Results), len(documents))
	}
	scores := make([]float64, len(documents))
	seen := make([]bool, len(documents))
	for _, r := range out.Results {
		if r.Index < 0 || r.Index >= len(documents) {
			return nil, Usage{}, fmt.Errorf("rerank %s: result index %d out of range", model, r.Index)
		}
		if seen[r.Index] {
			return nil, Usage{}, fmt.Errorf("rerank %s: result index %d repeated", model, r.Index)
		}
		scores[r.Index] = r.RelevanceScore
		seen[r.Index] = true
	}
	if err := ValidScores(model, scores); err != nil {
		return nil, Usage{}, err
	}
	var usage Usage
	if out.Usage != nil {
		usage = Usage{InputTokens: out.Usage.PromptTokens}
		if usage.InputTokens <= 0 {
			usage.InputTokens = out.Usage.TotalTokens // vLLM reports total_tokens only
		}
		if usage.InputTokens < 0 {
			usage.InputTokens = 0
		}
	}
	return scores, usage, nil
}

// ValidScores rejects NaN/±Inf wherever a score appears — a non-finite
// relevance must never ride toward a consumer (E2). openaiClient.Rerank
// guards its decoded answer; serve.HandleRerank guards every Reranker's
// return, however implemented.
func ValidScores(model string, scores []float64) error {
	for i, s := range scores {
		if math.IsNaN(s) || math.IsInf(s, 0) {
			return fmt.Errorf("rerank %s: non-finite score at index %d", model, i)
		}
	}
	return nil
}

// ListedOwner is the listing's owned_by per model ("" = unlisted).
func (c *openaiClient) ListedOwner(model string) string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.listOwner[model]
}
