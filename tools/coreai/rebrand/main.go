// Command rebrand rewrites, in place, exports and Core ML packages made before the rename of
// hwnpu to bonsaiai as bonsaiai makes them now (internal/coreai/rebrand): rebrand DIR... prints
// what it changed in each.
package main

import (
	"fmt"
	"os"

	"github.com/shibukawa/bonsaiai/internal/coreai/rebrand"
)

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: rebrand DIR...")
		os.Exit(2)
	}
	for _, dir := range os.Args[1:] {
		changed, err := rebrand.Dir(dir)
		if err != nil {
			fmt.Fprintf(os.Stderr, "%s: %v\n", dir, err)
			os.Exit(1)
		}
		for _, c := range changed {
			fmt.Printf("%s: %s\n", dir, c)
		}
	}
}
