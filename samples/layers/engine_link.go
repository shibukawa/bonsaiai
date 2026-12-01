package main

// The engine lets the sample run its models in its own process (BONSAIAI_DAEMON=off); without it, an
// app runs them through bonsaiaid alone (docs/design/bonsaiaid.md, "Clients without the engine").
import _ "github.com/shibukawa/bonsaiai/ai/engine"
