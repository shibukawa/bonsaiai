package main

import (
	"context"
	"errors"
	"fmt"
	"os"

	"github.com/shibukawa/bonsaiai/internal/console"
	"github.com/shibukawa/bonsaiai/internal/daemon"
)

// UICmd is bonsaiai ui: bonsaiaid's web page (docs/design/bonsaiaid-web.md), opened in the browser
// with its token. bonsaiaid is started first when none answers, as a command's first request does.
type UICmd struct {
	Print bool `help:"Print the page's address (with its token) instead of opening it."`
}

func (c UICmd) Run(ctx context.Context) error {
	cl, err := daemon.Use(ctx, "on", console.Log(os.Stderr))
	if err != nil {
		return err
	}
	if cl == nil {
		return errors.New("bonsaiai ui: " + daemon.ModeEnv + "=off: the web page is bonsaiaid's")
	}
	base := cl.Server.Web
	if base == "" {
		return fmt.Errorf("bonsaiai ui: bonsaiaid (build %s) serves no web page: %s=off, its port could not be taken (its log: %s), or it is older than this bonsaiai (go install ./cmd/bonsaiaid && bonsaiai service restart)",
			cl.Server.Build, daemon.WebEnv, daemon.LogWhere())
	}
	token, err := daemon.WebToken()
	if err != nil {
		return fmt.Errorf("bonsaiai ui: the page's token: %w", err)
	}
	u := daemon.WebURL(base, token)
	if c.Print {
		fmt.Println(u)
		return nil
	}
	fmt.Fprintf(os.Stderr, "opening %s\n", base)
	if err := openBrowser(u); err != nil {
		return fmt.Errorf("bonsaiai ui: %w (bonsaiai ui --print gives the address)", err)
	}
	return nil
}
