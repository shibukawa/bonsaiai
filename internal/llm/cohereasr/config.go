// Package cohereasr converts Cohere's Transcribe 2 (Hugging Face `cohere_asr_v2`,
// CohereAsrV2ForConditionalGeneration: cohere-transcribe-2.0 and cohere-transcribe-2.0-nano) into
// programs for the Neural Engine: the audio encoder (architecture cohere-asr-encoder, chosen with
// -arch), the program that turns its output into the decoder's cross attention keys and values
// (cohere-asr-cross, -arch) and the text decoder (cohere-asr, what model_type cohere_asr_v2
// selects).
//
// The structure follows transformers' modeling_cohere_asr_v2.py (pinned in docs/design/
// audio-models.md). The encoder is a FastConformer: a downsampler of three stride 2 convolutions
// over (time, mel) that divides the 10 ms log mel frames by 8 (a 3x3 convolution, then twice a
// depthwise 3x3 and a pointwise one, each followed by SiLU), a linear to the encoder's width, then
// macaron Conformer blocks (pre RMSNorm: half a SwiGLU feed forward, bidirectional attention with
// per head QK RMSNorm and RoPE, the convolution module of a GLU, a depthwise convolution, batch
// norm and SiLU, and the other half feed forward), and a final RMSNorm. The decoder is a pre
// RMSNorm stack of causal grouped query self attention (QK norm, RoPE), cross attention over the
// encoder's output projected to its width (QK norm, no RoPE) and a SwiGLU MLP; its output layer is
// the token embeddings. The word timestamp heads (alignment_head) are not converted.
package cohereasr

import (
	"encoding/json"
	"fmt"
	"slices"
)

// EncoderConfig is the subset of encoder_config the conversion needs.
type EncoderConfig struct {
	HiddenSize       int     `json:"hidden_size"`
	NumLayers        int     `json:"num_hidden_layers"`
	NumHeads         int     `json:"num_attention_heads"`
	HeadDim          int     `json:"head_dim"`
	IntermediateSize int     `json:"intermediate_size"`
	HiddenAct        string  `json:"hidden_act"`
	SubsamplerAct    string  `json:"subsampler_hidden_act"`
	AttentionBias    bool    `json:"attention_bias"`
	MLPBias          bool    `json:"mlp_bias"`
	ConvolutionBias  bool    `json:"convolution_bias"`
	ConvKernel       int     `json:"conv_kernel_size"`
	SubsamplingFact  int     `json:"subsampling_factor"`
	SubChannels      int     `json:"subsampling_conv_channels"`
	SubKernel        int     `json:"subsampling_conv_kernel_size"`
	SubStride        int     `json:"subsampling_conv_stride"`
	MelBins          int     `json:"num_mel_bins"`
	RMSNormEps       float64 `json:"rms_norm_eps"`
	Rope             rope    `json:"rope_parameters"`
	// Settings of the original config that transformers' modeling file does not read but
	// hard codes: o_proj has a bias, the feed forwards' residual is halved, the attention has QK
	// norms. A checkpoint that says otherwise is not that model.
	AttentionOutputBias *bool    `json:"attention_output_bias"`
	FFResidualScale     *float64 `json:"feed_forward_residual_scale"`
	QKNorm              *bool    `json:"qk_norm"`
}

// DecoderConfig is the subset of decoder_config the conversion needs.
type DecoderConfig struct {
	VocabSize        int     `json:"vocab_size"`
	HiddenSize       int     `json:"hidden_size"`
	NumLayers        int     `json:"num_hidden_layers"`
	NumHeads         int     `json:"num_attention_heads"`
	NumKVHeads       int     `json:"num_key_value_heads"`
	HeadDim          int     `json:"head_dim"`
	IntermediateSize int     `json:"intermediate_size"`
	HiddenAct        string  `json:"hidden_act"`
	RMSNormEps       float64 `json:"rms_norm_eps"`
	MaxPositions     int     `json:"max_position_embeddings"`
	AttentionBias    bool    `json:"attention_bias"`
	MLPBias          bool    `json:"mlp_bias"`
	Rope             rope    `json:"rope_parameters"`
	SlidingWindow    *int    `json:"sliding_window"`
	LayerTypes       []any   `json:"layer_types"`
}

type rope struct {
	Type                string   `json:"rope_type"`
	Theta               float64  `json:"rope_theta"`
	PartialRotaryFactor *float64 `json:"partial_rotary_factor"`
}

// Config is what the conversion needs of a cohere_asr_v2 config.json.
type Config struct {
	ModelType     string        `json:"model_type"`
	Architectures []string      `json:"architectures"`
	Enc           EncoderConfig `json:"encoder_config"`
	Dec           DecoderConfig `json:"decoder_config"`
	VocabSize     int           `json:"vocab_size"`
	TieEmbeddings *bool         `json:"tie_word_embeddings"`
	StartToken    int           `json:"decoder_start_token_id"`
	EOSToken      int           `json:"eos_token_id"`
	PadToken      int           `json:"pad_token_id"`
}

// batchNormEps is nn.BatchNorm1d's default, the convolution module's norm.
const batchNormEps = 1e-5

// ParseConfig parses config.json and rejects settings the conversion does not handle.
func ParseConfig(raw []byte) (*Config, error) {
	// transformers' defaults (configuration_cohere_asr_v2.py) for what a config.json may leave out
	c := Config{
		Enc: EncoderConfig{HiddenAct: "silu", SubsamplerAct: "silu", ConvolutionBias: true, ConvKernel: 9, SubsamplingFact: 8,
			SubChannels: 256, SubKernel: 3, SubStride: 2, MelBins: 128, MLPBias: true, RMSNormEps: 2.44140625e-10,
			Rope: rope{Type: "default", Theta: 10000}},
		Dec: DecoderConfig{HiddenAct: "silu", MaxPositions: 4096, RMSNormEps: 2.44140625e-10, HeadDim: 128,
			Rope: rope{Type: "default", Theta: 10000}},
		StartToken: 13764, EOSToken: 3, PadToken: 2,
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("cohereasr: %w", err)
	}
	if c.ModelType != "cohere_asr_v2" {
		return nil, fmt.Errorf("cohereasr: model_type %q is not cohere_asr_v2", c.ModelType)
	}
	for _, a := range c.Architectures {
		if !slices.Contains([]string{"CohereAsrV2ForConditionalGeneration", "CohereAsrV2Model"}, a) {
			return nil, fmt.Errorf("cohereasr: architecture %s is not supported (CohereAsrV2ForConditionalGeneration)", a)
		}
	}
	e, d := &c.Enc, &c.Dec
	if e.HeadDim == 0 && e.NumHeads > 0 {
		e.HeadDim = e.HiddenSize / e.NumHeads
	}
	if d.NumKVHeads == 0 {
		d.NumKVHeads = d.NumHeads
	}
	if c.VocabSize == 0 {
		c.VocabSize = d.VocabSize
	}
	switch {
	case e.HiddenSize <= 0 || e.NumLayers <= 0 || e.NumHeads <= 0 || e.IntermediateSize <= 0 || e.HeadDim <= 0 || e.HeadDim%2 != 0:
		return nil, fmt.Errorf("cohereasr: encoder of width %d, %d layers, %d heads of %d, MLP %d", e.HiddenSize, e.NumLayers, e.NumHeads, e.HeadDim, e.IntermediateSize)
	case e.HiddenAct != "silu" || e.SubsamplerAct != "silu":
		return nil, fmt.Errorf("cohereasr: encoder activations %q and %q (silu)", e.HiddenAct, e.SubsamplerAct)
	case e.SubsamplingFact != 8 || e.SubKernel != 3 || e.SubStride != 2:
		// three stride 2 stages of 3x3 kernels with padding 1, as the downsampler is built
		return nil, fmt.Errorf("cohereasr: subsampling by %d with kernels of %d and stride %d (8, 3, 2)", e.SubsamplingFact, e.SubKernel, e.SubStride)
	case e.SubChannels <= 0 || e.MelBins <= 0:
		return nil, fmt.Errorf("cohereasr: %d subsampling channels, %d mel bins", e.SubChannels, e.MelBins)
	case e.ConvKernel <= 0 || e.ConvKernel%2 == 0:
		return nil, fmt.Errorf("cohereasr: conv_kernel_size %d is not odd", e.ConvKernel)
	case e.AttentionOutputBias != nil && !*e.AttentionOutputBias:
		return nil, fmt.Errorf("cohereasr: attention_output_bias false (transformers' o_proj has a bias)")
	case e.FFResidualScale != nil && *e.FFResidualScale != 0.5:
		return nil, fmt.Errorf("cohereasr: feed_forward_residual_scale %g (transformers' is 0.5)", *e.FFResidualScale)
	case e.QKNorm != nil && !*e.QKNorm:
		return nil, fmt.Errorf("cohereasr: qk_norm false (transformers' attention has QK norms)")
	case d.HiddenSize <= 0 || d.NumLayers <= 0 || d.NumHeads <= 0 || d.NumKVHeads <= 0 || d.NumHeads%d.NumKVHeads != 0 || d.HeadDim <= 0 || d.HeadDim%2 != 0:
		return nil, fmt.Errorf("cohereasr: decoder of width %d, %d layers, %d heads (%d kv) of %d", d.HiddenSize, d.NumLayers, d.NumHeads, d.NumKVHeads, d.HeadDim)
	case d.NumHeads*d.HeadDim != d.HiddenSize:
		// the cross attention's keys and values are num_attention_heads heads of the decoder's
		// width, its output projection from heads x head_dim
		return nil, fmt.Errorf("cohereasr: decoder heads %d x %d is not its width %d", d.NumHeads, d.HeadDim, d.HiddenSize)
	case d.IntermediateSize <= 0 || d.VocabSize <= 0 || d.MaxPositions <= 0:
		return nil, fmt.Errorf("cohereasr: decoder MLP %d, vocabulary %d, %d positions", d.IntermediateSize, d.VocabSize, d.MaxPositions)
	case d.HiddenAct != "silu":
		return nil, fmt.Errorf("cohereasr: decoder hidden_act %q (silu)", d.HiddenAct)
	case d.SlidingWindow != nil || len(d.LayerTypes) > 0:
		return nil, fmt.Errorf("cohereasr: the decoder's sliding window attention is not supported")
	case c.VocabSize != d.VocabSize:
		return nil, fmt.Errorf("cohereasr: vocab_size %d, the decoder's %d", c.VocabSize, d.VocabSize)
	case c.TieEmbeddings != nil && !*c.TieEmbeddings:
		return nil, fmt.Errorf("cohereasr: tie_word_embeddings false (proj_out is the token embeddings)")
	}
	for _, r := range []rope{e.Rope, d.Rope} {
		if r.Type != "default" || r.Theta <= 0 || r.PartialRotaryFactor != nil && *r.PartialRotaryFactor != 1 {
			return nil, fmt.Errorf("cohereasr: rope %q of theta %g is not supported (default, over the whole head)", r.Type, r.Theta)
		}
	}
	return &c, nil
}

// Tokens is the encoder's positions for frames mel frames: each stride 2 stage keeps ceil(n/2).
func Tokens(frames int) int {
	for range 3 {
		frames = (frames + 1) / 2
	}
	return frames
}

// The checkpoint's tensor names, NeMo's: transformers renames them as it loads them
// (conversion_mapping.py's cohere_asr_v2, renames alone), e.g. encoder.pre_encode.conv to
// encoder.subsampler.layers, transf_decoder._decoder.layers.N.self_attention to
// decoder.layers.N.self_attn.
const (
	encPrefix   = "encoder."
	decPrefix   = "transf_decoder._decoder."
	projector   = decPrefix + "encoder_bridge.weight"
	embedTokens = decPrefix + "embedding.token_embedding.weight"
)

func encLayer(i int) string { return fmt.Sprintf("%slayers.%d.", encPrefix, i) }
func decLayer(i int) string { return fmt.Sprintf("%slayers.%d.", decPrefix, i) }
