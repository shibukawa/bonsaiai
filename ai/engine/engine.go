// Package engine runs bonsaiai's models in this process: imported (import _
// "github.com/shibukawa/bonsaiai/ai/engine"), the ai package, modelstore and the packages of models
// (ai/text, ...) prepare and load the models here when they do not go through bonsaiaid
// (BONSAIAI_DAEMON=off), as bonsaiaid's engine, bonsaiai-dev and the tests do. Without it a client runs its
// models through bonsaiaid alone (docs/design/bonsaiaid.md, "Clients without the engine").
package engine

import (
	_ "github.com/shibukawa/bonsaiai/ai/imagegen/engine" // the picture models
	_ "github.com/shibukawa/bonsaiai/ai/sound/engine"    // the sound models
	_ "github.com/shibukawa/bonsaiai/ai/speech/engine"   // the speech models
	_ "github.com/shibukawa/bonsaiai/ai/text/engine"     // the text models
	_ "github.com/shibukawa/bonsaiai/ai/vision/engine"   // the models of pictures read
	_ "github.com/shibukawa/bonsaiai/internal/aiengine"
)
