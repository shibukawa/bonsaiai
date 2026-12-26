package main

import (
	"io"
	"log/slog"
	"path/filepath"
	"testing"

	"example.com/scrum/internal/model"
)

func TestFileStore(t *testing.T) {
	path := filepath.Join(t.TempDir(), "scrum.json")
	fs, err := openStore(path)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := fs.mem.CreateProduct(model.Product{Name: "Shop"}); err != nil {
		t.Fatal(err)
	}
	fs.save(slog.New(slog.NewTextHandler(io.Discard, nil)))

	again, err := openStore(path)
	if err != nil {
		t.Fatal(err)
	}
	if products := again.mem.Products(); len(products) != 1 || products[0].Name != "Shop" {
		t.Fatalf("products after reopening: %+v", products)
	}
}

func TestMemoryOnly(t *testing.T) {
	fs, err := openStore("")
	if err != nil {
		t.Fatal(err)
	}
	if err := fs.flush(); err != nil {
		t.Fatalf("flush without a file: %v", err)
	}
}

func TestBadFlag(t *testing.T) {
	if err := run([]string{"-nope"}); err == nil {
		t.Fatal("run took an unknown flag")
	}
}
