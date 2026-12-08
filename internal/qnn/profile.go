//go:build arm64 || amd64

package qnn

import (
	"runtime"
	"unsafe"
)

// profileEventData is QnnProfile_EventData_t.
type profileEventData struct {
	Type       uint32
	Unit       uint32
	Value      uint64
	Identifier *byte
}

// Profile collects what the backend reports of the runs given it (QnnProfile): the HTP's time
// a run and, detailed, an operation.
type Profile struct {
	b *Backend
	h uintptr
}

// Profile levels (QnnProfile_Level_t).
const (
	ProfileBasic    = 1
	ProfileDetailed = 2
)

// NewProfile creates a profile of the level.
func (b *Backend) NewProfile(level uint32) (*Profile, error) {
	p := &Profile{b: b}
	if err := b.api.check("QnnProfile_create", b.api.profileCreate(b.h, level, &p.h)); err != nil {
		return nil, err
	}
	return p, nil
}

// Close frees the profile.
func (p *Profile) Close() error { return p.b.api.check("QnnProfile_free", p.b.api.profileFree(p.h)) }

// ProfileEvent is one event: what it is (the identifier: an operation's name), its value in its
// unit (QnnProfile_EventUnit_t: 1 µs, 2 bytes, 3 cycles, 4 count, 5 object...), and its
// sub-events.
type ProfileEvent struct {
	Name      string
	Type      uint32
	Unit      uint32
	Value     uint64
	SubEvents []ProfileEvent
}

// Events returns the events collected so far.
func (p *Profile) Events() ([]ProfileEvent, error) {
	var ids *uint64
	var n uint32
	if err := p.b.api.check("QnnProfile_getEvents", p.b.api.profileGetEvents(p.h, &ids, &n)); err != nil {
		return nil, err
	}
	return p.events(ids, n)
}

func (p *Profile) events(ids *uint64, n uint32) ([]ProfileEvent, error) {
	if n == 0 || ids == nil {
		return nil, nil
	}
	var out []ProfileEvent
	for _, id := range unsafe.Slice(ids, n) {
		var d profileEventData
		if err := p.b.api.check("QnnProfile_getEventData", p.b.api.profileGetEventData(id, &d)); err != nil {
			return nil, err
		}
		e := ProfileEvent{Name: gostr(d.Identifier), Type: d.Type, Unit: d.Unit, Value: d.Value}
		var sub *uint64
		var m uint32
		if p.b.api.profileGetSubEvents(id, &sub, &m) == 0 && m > 0 {
			s, err := p.events(sub, m)
			if err != nil {
				return nil, err
			}
			e.SubEvents = s
		}
		out = append(out, e)
	}
	return out, nil
}

// ExecuteProfiled runs the graph as Execute, its events into p.
func (g *Graph) ExecuteProfiled(in, out []Tensor, p *Profile) error {
	var ip, op *Tensor
	if len(in) > 0 {
		ip = &in[0]
	}
	if len(out) > 0 {
		op = &out[0]
	}
	err := g.c.b.api.check("QnnGraph_execute", g.c.b.api.graphExecute(g.h, ip, uint32(len(in)), op, uint32(len(out)), p.h, 0))
	runtime.KeepAlive(in)
	runtime.KeepAlive(out)
	return err
}

// FinalizeProfiled finalizes the graph as Finalize, with a profile (the HTP reports a run's
// operations only of a graph finalized so).
func (g *Graph) FinalizeProfiled(p *Profile) error {
	err := g.c.b.api.check("QnnGraph_finalize", g.c.b.api.graphFinalize(g.h, p.h, 0))
	runtime.KeepAlive(g.keep)
	g.keep = nil
	return err
}
