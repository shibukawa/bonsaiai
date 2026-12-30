// Command scrumd serves a Scrum team's backlog: the JSON API under /api and the page at /.
//
// Usage:
//
//	scrumd [-addr :8080] [-data scrum.json] [-owner owner@example.com]
//
// With -data, everything is kept in that JSON file: read at start, written after each change
// and on exit. Without it, the data lives as long as the process. A service with no users
// starts with one, a product owner whose address is -owner, to log in with.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"example.com/scrum/internal/api"
	"example.com/scrum/internal/auth"
	"example.com/scrum/internal/clock"
	"example.com/scrum/internal/service"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintln(os.Stderr, "scrumd:", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	flags := flag.NewFlagSet("scrumd", flag.ContinueOnError)
	addr := flags.String("addr", ":8080", "the address to listen on")
	data := flags.String("data", "", "the JSON `file` to keep the data in (none: memory only)")
	owner := flags.String("owner", "owner@example.com", "the address of the first user, if there is none")
	if err := flags.Parse(args); err != nil {
		return err
	}
	log := slog.New(slog.NewTextHandler(os.Stderr, nil))

	db, err := openStore(*data)
	if err != nil {
		return err
	}
	svc := service.New(db.mem, clock.System{})
	if u, added, err := svc.EnsureOwner("Product Owner", *owner); err != nil {
		return fmt.Errorf("first user: %w", err)
	} else if added {
		log.Info("added the first user", "email", u.Email, "role", u.Role)
		db.save(log)
	}

	srv := &http.Server{
		Addr: *addr,
		Handler: api.New(api.Config{
			Service:  svc,
			Sessions: auth.NewSessions(clock.System{}, auth.DefaultTTL),
			Logger:   log,
			OnChange: func() { db.save(log) },
		}),
		ReadHeaderTimeout: 10 * time.Second,
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	errc := make(chan error, 1)
	go func() {
		log.Info("listening", "addr", *addr, "data", *data)
		errc <- srv.ListenAndServe()
	}()

	select {
	case err := <-errc:
		return err
	case <-ctx.Done():
	}
	log.Info("shutting down")
	shutdown, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := srv.Shutdown(shutdown); err != nil && !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return db.flush()
}
