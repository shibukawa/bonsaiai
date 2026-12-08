package main

import (
	"context"
	"fmt"
	"sort"
	"strings"

	"github.com/shibukawa/bonsaiai/internal/chatcli"

	"github.com/shibukawa/bonsaiai/ai"
	"github.com/shibukawa/bonsaiai/ai/text"
	"github.com/shibukawa/bonsaiai/internal/console"
)

// SearchCmd is "bonsaiai-chat search": each text typed is a document kept for searching, and a text
// starting with ? is a query, which lists the documents most similar to it.
type SearchCmd struct {
	Model string `short:"m" default:"embedding" placeholder:"NAME" help:"The embedding model: a name of bonsaiai-chat models, embedding for the one picked for the machine's memory, or a Hugging Face repository OWNER/NAME."`
	chatcli.LoadFlags
	chatcli.EmbedFlags
}

// Run loads the model and searches.
func (c *SearchCmd) Run(ctx context.Context, stop context.CancelFunc) error {
	st, cat, err := c.LoadFlags.Prepare(ctx)
	if err != nil {
		return err
	}
	u, defs, err := chatcli.EmbedUse(st, cat, c.Model, &c.EmbedFlags)
	if err != nil {
		return err
	}
	st.Definitions = defs
	app := ai.NewApp("bonsaiai-chat", u)
	app.Store = st
	rt, err := chatcli.Open(ctx, app)
	if err != nil {
		return err
	}
	defer rt.Close()
	e, err := u.Get(ctx, rt)
	if err != nil {
		return err
	}
	stop()
	return search(e)
}

// search is the interactive search by embeddings.
func search(e *text.Embedder) error {
	type doc struct {
		text string
		v    []float32
	}
	var docs []doc
	console.Notef("%s: %d dimensions, up to %d tokens a text. Each input is a document to search; ?TEXT searches them, /list shows them, /reset clears them, /exit (or Ctrl-D) quits, /help lists the commands\n",
		e.Name(), e.Dim(), e.MaxTokens())
	ed := console.NewEditor("search")
	cs := chatcli.Commands{
		{Names: []string{"list"}, About: "show the documents", Run: func(string) bool {
			for i, d := range docs {
				fmt.Printf("%3d  %s\n", i+1, oneLine(d.text))
			}
			return false
		}},
		{Names: []string{"reset", "clear", "new"}, About: "clear the documents", Run: func(string) bool {
			docs = docs[:0]
			console.Notef("[documents cleared]\n")
			return false
		}},
		chatcli.QuitCommand(),
	}
	for {
		line, ok := chatcli.Read(ed)
		if !ok {
			return nil
		}
		if line == "" {
			continue
		}
		if handled, quit := cs.Do(line); handled {
			if quit {
				return nil
			}
			continue
		}
		query := false
		if strings.HasPrefix(line, "?") || strings.HasPrefix(line, "？") {
			query = true
			line = strings.TrimSpace(strings.TrimPrefix(strings.TrimPrefix(line, "?"), "？"))
		}
		r, err := e.Embed(context.Background(), line, text.EmbedOptions{Query: query, Truncate: true})
		if err != nil {
			chatcli.PrintError(err)
			continue
		}
		cut := ""
		if r.Truncated {
			cut = fmt.Sprintf(", cut to %d", e.MaxTokens())
		}
		if !query {
			docs = append(docs, doc{line, r.Vector})
			console.Notef("[document %d: %d tokens%s in %.2fs]\n", len(docs), r.Tokens, cut, r.Took.Seconds())
			continue
		}
		if len(docs) == 0 {
			console.Notef("[no documents yet: type some first]\n")
			continue
		}
		order := make([]int, len(docs))
		sim := make([]float64, len(docs))
		for i, d := range docs {
			order[i], sim[i] = i, text.Cosine(r.Vector, d.v)
		}
		sort.SliceStable(order, func(a, b int) bool { return sim[order[a]] > sim[order[b]] })
		for _, i := range order[:min(len(order), 10)] {
			fmt.Printf("%.3f  %3d  %s\n", sim[i], i+1, oneLine(docs[i].text))
		}
		console.Notef("[query: %d tokens%s in %.2fs]\n", r.Tokens, cut, r.Took.Seconds())
	}
}

// oneLine shortens a text to one line of at most 60 characters for a list.
func oneLine(s string) string {
	s = strings.Join(strings.Fields(s), " ")
	if r := []rune(s); len(r) > 60 {
		return string(r[:59]) + "…"
	}
	return s
}
