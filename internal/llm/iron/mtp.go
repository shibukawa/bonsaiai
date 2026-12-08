package iron

import (
	"context"
	"errors"
	"fmt"
)

// The multi-token prediction layer's version (tools/amd/iron_qwen4.py's mtp_body, iron_export_lm.py
// --mtp): a call of MTPRows token ids reads the model's last streams of each row of the call just
// before it (the decode step's row 0, a prompt chunk's last row at row 0, a check's rows: the
// MTP_H buffer), row r with the token after that row's position, and returns each row's logits,
// its guess of the token after that one. Its KV cache is its own, by positions the host counts
// from where it began drafting (RoPE sees the offsets alone): MTP's start.

// MTPRows is the rows a call of the MTP layer runs, 0 for an export without the version.
func (m *Model) MTPRows() int {
	if m.mtp == nil || len(m.mtp.m.Inputs) == 0 {
		return 0
	}
	return m.mtp.m.Inputs[0].Shape[0]
}

// MTPCache is the positions the MTP layer's cache holds: its rows in the manifest, else the context.
func (m *Model) MTPCache() int {
	if r := m.Manifest.CacheRows["mtp.layers.0.cache.keys"]; r > 0 {
		return r
	}
	return m.Manifest.Config.MaxSeqLen
}

// MTP runs the MTP layer on ids (MTPRows of them) at its own positions from start, right after the
// model's call whose rows it reads, and returns each row's logits.
func (m *Model) MTP(ctx context.Context, ids []int32, start int) ([][]float32, error) {
	if m.released {
		return nil, errReleased
	}
	v := m.mtp
	R := m.MTPRows()
	if R == 0 {
		return nil, errors.New("iron: the export has no multi-token prediction layer (export it with --mtp)")
	}
	if len(ids) != R {
		return nil, fmt.Errorf("iron: %d tokens for the MTP layer, the version takes %d", len(ids), R)
	}
	if start < 0 || start+R > m.MTPCache() {
		return nil, fmt.Errorf("iron: MTP rows from %d past its cache of %d", start, m.MTPCache())
	}
	values, err := m.complete(v, callValues(ids[R-1], start+R-1, start, R))
	if err != nil {
		return nil, err
	}
	for _, in := range v.m.Inputs {
		if in.DType != "int32" {
			return nil, fmt.Errorf("iron: input %s of %s is not token ids", in.Name, in.DType)
		}
		if err := m.writeInput(v, in.Name, int32Bytes(ids)); err != nil {
			return nil, err
		}
	}
	for _, e := range v.m.Encoders {
		if err := m.encode(v, &e, ids, values); err != nil {
			return nil, err
		}
	}
	if err := m.carry(v, values); err != nil {
		return nil, err
	}
	if err := m.runRows(ctx, v, values, "mtp"); err != nil {
		return nil, err
	}
	return m.rowLogits(v, R)
}
