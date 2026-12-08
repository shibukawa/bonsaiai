//go:build arm64 || amd64

package qnn

import (
	"errors"
	"fmt"
	"unsafe"

	"github.com/shibukawa/bonsaiai/internal/dl"
)

// Perf is an HTP performance vote (QnnHtpPerfInfrastructure, DCVS_V3): how the HTP's clocks and
// voltages follow the load. The presets are QNN's samples' (qnn-net-run --perf_profile).
type Perf string

const (
	PerfDefault   Perf = ""             // no vote: the driver's DCVS decides
	PerfBurst     Perf = "burst"        // the highest corners, DCVS off, no sleep
	PerfBurstIdle Perf = "burst-nopoll" // burst's corners, the CPU waiting without polling the RPC
	PerfPoll      Perf = "poll"         // the driver's DCVS, the CPU polling the RPC for the results a while (PollMicros)
	PerfHigh      Perf = "high"         // turbo corners, DCVS off
	PerfBalanced  Perf = "balanced"     // nominal+ corners, DCVS on
	PerfSaver     Perf = "powersaver"   // SVS corners, DCVS on
)

// Voltage corners (QnnHtpPerfInfrastructure_VoltageCorner_t) and power modes.
const (
	vcornerSVS     = 0x40
	vcornerNOM     = 0x60
	vcornerNOMPlus = 0x70
	vcornerTurbo   = 0x80
	vcornerMax     = 0xA0

	powerModeUpDown      = 0x1
	powerModePowerSaver  = 0x4
	powerModePerformance = 0x10

	configDCVSv3           = 1
	configRPCLatency       = 2
	configRPCPollingTime   = 3
	infraTypePerf          = 0
	fnDeviceInfrastructure = 39
)

// powerConfig is QnnHtpPerfInfrastructure_PowerConfig_t: the option and a union of uint32s (the
// largest, DCVS_V3_EXP, has 16).
type powerConfig struct {
	Option uint32
	U      [16]uint32
}

// PollMicros is the longest the host polls the RPC for a call's end with PerfPoll (µs, up to
// 9999), after which it waits to be woken. 4000 covers a part of LFM3-1.7B split at its attention
// (3.5 ms) and its attention (0.35 ms): 37.3 tokens a second against 21.8 unpolled and 40.9 with
// burst, at 462 mJ a token of the whole system against 446 and 489 (a long conversation: 40.0,
// 402 mJ against 23.8 and 437); 1000: 27.5, 404 mJ (docs/design/performance.md).
var PollMicros uint32 = 4000

// SetPerf votes the HTP's performance for this process (one power config id a backend).
func (b *Backend) SetPerf(p Perf) error {
	a := b.api
	if a.perfSet == nil {
		var infra unsafe.Pointer
		if err := a.check("QnnDevice_getInfrastructure", a.deviceGetInfrastructure(&infra)); err != nil {
			return err
		}
		// QnnHtpDevice_Infrastructure_t: infraType, then QnnHtpDevice_PerfInfrastructure_t's functions
		if infra == nil || *(*uint32)(infra) != infraTypePerf {
			return errors.New("qnn: the device has no performance infrastructure")
		}
		fns := unsafe.Slice((*uintptr)(unsafe.Add(infra, 8)), 4)
		if err := dl.BindAddr(&a.perfCreate, fns[0]); err != nil {
			return err
		}
		if err := dl.BindAddr(&a.perfSet, fns[2]); err != nil {
			return err
		}
	}
	if b.powerID == 0 {
		var id uint32
		if h := a.perfCreate(0, 0, &id); h != 0 {
			return &Error{Op: "createPowerConfigId", Code: h & 0xFFFF}
		}
		b.powerID = id
	}
	var dcvs powerConfig
	dcvs.Option = configDCVSv3
	d := &dcvs.U
	d[0] = b.powerID // contextId
	d[1] = 1         // setDcvsEnable
	set := func(mode uint32, dcvsOn bool, sleepLatency uint32, sleepOff bool, bus, core [3]uint32) {
		if dcvsOn {
			d[2] = 1
		}
		d[3] = mode
		d[4], d[5] = 1, sleepLatency
		d[6] = 1
		if sleepOff {
			d[7] = 1
		}
		d[8] = 1
		d[9], d[10], d[11] = bus[0], bus[1], bus[2]
		d[12] = 1
		d[13], d[14], d[15] = core[0], core[1], core[2]
	}
	rpc := []powerConfig{}
	switch p {
	case PerfDefault:
		return nil
	case PerfBurst:
		set(powerModePerformance, false, 40, true, [3]uint32{vcornerMax, vcornerMax, vcornerMax}, [3]uint32{vcornerMax, vcornerMax, vcornerMax})
		rpc = append(rpc, powerConfig{Option: configRPCLatency, U: [16]uint32{100}}, powerConfig{Option: configRPCPollingTime, U: [16]uint32{9999}})
	case PerfPoll:
		rpc = append(rpc, powerConfig{Option: configRPCLatency, U: [16]uint32{100}}, powerConfig{Option: configRPCPollingTime, U: [16]uint32{PollMicros}})
		cfgs := []*powerConfig{&rpc[0], &rpc[1], nil}
		if h := a.perfSet(b.powerID, &cfgs[0]); h != 0 {
			return &Error{Op: "setPowerConfig(" + string(p) + ")", Code: h & 0xFFFF}
		}
		return nil
	case PerfBurstIdle:
		set(powerModePerformance, false, 40, true, [3]uint32{vcornerMax, vcornerMax, vcornerMax}, [3]uint32{vcornerMax, vcornerMax, vcornerMax})
		rpc = append(rpc, powerConfig{Option: configRPCLatency, U: [16]uint32{100}})
	case PerfHigh:
		set(powerModePerformance, false, 100, false, [3]uint32{vcornerTurbo, vcornerTurbo, vcornerTurbo}, [3]uint32{vcornerTurbo, vcornerTurbo, vcornerTurbo})
		rpc = append(rpc, powerConfig{Option: configRPCLatency, U: [16]uint32{100}})
	case PerfBalanced:
		set(powerModeUpDown, true, 1000, false, [3]uint32{vcornerNOM, vcornerNOMPlus, vcornerNOMPlus}, [3]uint32{vcornerNOM, vcornerNOMPlus, vcornerNOMPlus})
	case PerfSaver:
		set(powerModePowerSaver, true, 1000, false, [3]uint32{vcornerSVS, vcornerSVS, vcornerSVS}, [3]uint32{vcornerSVS, vcornerSVS, vcornerSVS})
	default:
		return fmt.Errorf("qnn: unknown performance %q", p)
	}
	cfgs := []*powerConfig{&dcvs}
	for i := range rpc {
		cfgs = append(cfgs, &rpc[i])
	}
	cfgs = append(cfgs, nil)
	if h := a.perfSet(b.powerID, &cfgs[0]); h != 0 {
		return &Error{Op: "setPowerConfig(" + string(p) + ")", Code: h & 0xFFFF}
	}
	return nil
}
