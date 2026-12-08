package speechwire

import (
	"encoding/json"
	"os"
	"path/filepath"
)

// The exports for AMD's NPU that a command's --model may name by their directory. IsSpeechExport
// and IsTranscribeExport are copies of speech.IsIronExport and transcribe.IsIronExport (the
// models' code, model-recipes.yaml); ai/speech/engine's tests check that they give the same.

// IsSpeechExport reports whether dir is an export of tools/amd/iron_lfm3speech.py.
func IsSpeechExport(dir string) bool {
	raw, err := os.ReadFile(filepath.Join(dir, "model.json"))
	if err != nil {
		return false
	}
	var m struct {
		Kind string `json:"kind"`
	}
	if json.Unmarshal(raw, &m) != nil || m.Kind != "lfm3speech" {
		return false
	}
	for _, f := range []string{"text/manifest.json", "depth/manifest.json", "codec/manifest.json", "tables.safetensors", "audio_tokenizer/config.json"} {
		if _, err := os.Stat(filepath.Join(dir, f)); err != nil {
			return false
		}
	}
	return true
}

// whisperMeta is model.json of an export of tools/amd/iron_whisper.py (transcribe.IronMeta), or
// of tools/amd/iron_cohere_asr.py (kind cohere_asr), whose fields of the same names are of the
// same types.
type whisperMeta struct {
	Kind   string `json:"kind"`
	Rows   int    `json:"rows"`
	ConvIn int    `json:"conv_in"`
	Vocab  int    `json:"vocab_pad"`
	Frames int    `json:"frames"`
	Config struct {
		Hidden    int `json:"hidden"`
		Mels      int `json:"mels"`
		DecLayers int `json:"dec_layers"`
		Positions int `json:"positions"`
		Targets   int `json:"targets"`
		Vocab     int `json:"vocab"`
	} `json:"config"`
}

// IsTranscribeExport reports whether dir is an export of tools/amd/iron_whisper.py or
// tools/amd/iron_cohere_asr.py.
func IsTranscribeExport(dir string) bool {
	raw, err := os.ReadFile(filepath.Join(dir, "model.json"))
	if err != nil {
		return false
	}
	var m whisperMeta
	if json.Unmarshal(raw, &m) != nil || m.Kind != "whisper" && m.Kind != "cohere_asr" {
		return false
	}
	need := []string{"decoder/manifest.json", "encoder/manifest.json"}
	if m.Kind == "cohere_asr" {
		need = append(need, "subsampler.safetensors", "decoder/embed.bin", "config.json", "tokenizer.json")
	}
	for _, f := range need {
		if _, err := os.Stat(filepath.Join(dir, f)); err != nil {
			return false
		}
	}
	return true
}
