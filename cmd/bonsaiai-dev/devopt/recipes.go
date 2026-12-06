package devopt

import "github.com/shibukawa/bonsaiai/internal/chat"

// bonsaiai-dev builds and checks the conversions: its definitions read the recipes
// (model-recipes.yaml) on any machine, a reader's too (chat.AlwaysRecipes). Every command of it
// takes its definitions through this package.
func init() { chat.AlwaysRecipes = true }
