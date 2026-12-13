// Package energymeter reads the machine's energy counters by rail, for measuring a section of a
// program: on Windows on Snapdragon the Energy Meter counters (NPU, MEMORY, SOC, CPU_CLUSTER_*,
// SYSTEM, ...), which docs/design/qualcomm.md section 7 measures with.
package energymeter

import (
	"errors"
	"fmt"
	"sort"
	"strings"
	"time"
)

// ErrUnavailable is returned where the machine has no such counters.
var ErrUnavailable = errors.New("energymeter: no energy counters")

// Sample is the energy each rail has used so far, in joules.
type Sample map[string]float64

// Meter reads the counters.
type Meter struct{ m *meter }

// Open opens the counters.
func Open() (*Meter, error) {
	m, err := open()
	if err != nil {
		return nil, err
	}
	return &Meter{m}, nil
}

// Read is the counters now.
func (m *Meter) Read() (Sample, error) { return m.m.read() }

// Close closes the counters.
func (m *Meter) Close() { m.m.close() }

// Span is the energy of a section: the rails' joules between two samples, and its time.
type Span struct {
	Joules map[string]float64
	Time   time.Duration
}

// Measure runs f and returns its section's energy.
func (m *Meter) Measure(f func() error) (Span, error) {
	a, err := m.Read()
	if err != nil {
		return Span{}, err
	}
	t0 := time.Now()
	if err := f(); err != nil {
		return Span{}, err
	}
	dt := time.Since(t0)
	b, err := m.Read()
	if err != nil {
		return Span{}, err
	}
	s := Span{Joules: map[string]float64{}, Time: dt}
	for k, v := range b {
		s.Joules[k] = v - a[k]
	}
	return s, nil
}

// Rails are the rails reported by default.
var Rails = []string{"npu", "memory", "soc", "cpu_cluster_1", "system"}

// PerItem formats the span per item (a token): mJ each and the mean watts, rail by rail.
func (s Span) PerItem(items int) string {
	var parts []string
	rails := Rails
	if len(rails) == 0 {
		for k := range s.Joules {
			rails = append(rails, k)
		}
		sort.Strings(rails)
	}
	for _, r := range rails {
		j, ok := s.Joules[r]
		if !ok {
			continue
		}
		parts = append(parts, fmt.Sprintf("%s %.1f mJ (%.2f W)", r, 1000*j/float64(items), j/s.Time.Seconds()))
	}
	return strings.Join(parts, ", ")
}
