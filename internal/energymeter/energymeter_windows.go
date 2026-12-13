//go:build windows

package energymeter

import (
	"fmt"
	"strings"
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"
)

var (
	pdh                   = windows.NewLazySystemDLL("pdh.dll")
	pdhOpenQuery          = pdh.NewProc("PdhOpenQueryW")
	pdhAddEnglishCounter  = pdh.NewProc("PdhAddEnglishCounterW")
	pdhCollectQueryData   = pdh.NewProc("PdhCollectQueryData")
	pdhGetRawCounterArray = pdh.NewProc("PdhGetRawCounterArrayW")
	pdhCloseQuery         = pdh.NewProc("PdhCloseQuery")
)

const pdhMoreData = 0x800007D2

// pdhRawCounterItem is PDH_RAW_COUNTER_ITEM_W on 64-bit Windows.
type pdhRawCounterItem struct {
	name        *uint16
	cStatus     uint32
	timeStamp   [2]uint32
	firstValue  int64
	secondValue int64
	multiCount  uint32
}

type meter struct {
	query, counter uintptr
}

func open() (*meter, error) {
	if err := pdh.Load(); err != nil {
		return nil, fmt.Errorf("%w: %v", ErrUnavailable, err)
	}
	m := &meter{}
	if r, _, _ := pdhOpenQuery.Call(0, 0, uintptr(unsafe.Pointer(&m.query))); r != 0 {
		return nil, fmt.Errorf("%w: PdhOpenQuery 0x%x", ErrUnavailable, r)
	}
	path, _ := syscall.UTF16PtrFromString(`\Energy Meter(*)\Energy`)
	if r, _, _ := pdhAddEnglishCounter.Call(m.query, uintptr(unsafe.Pointer(path)), 0, uintptr(unsafe.Pointer(&m.counter))); r != 0 {
		pdhCloseQuery.Call(m.query)
		return nil, fmt.Errorf("%w: no Energy Meter counters (0x%x)", ErrUnavailable, r)
	}
	return m, nil
}

func (m *meter) read() (Sample, error) {
	if r, _, _ := pdhCollectQueryData.Call(m.query); r != 0 {
		return nil, fmt.Errorf("energymeter: PdhCollectQueryData 0x%x", r)
	}
	var size, count uint32
	r, _, _ := pdhGetRawCounterArray.Call(m.counter, uintptr(unsafe.Pointer(&size)), uintptr(unsafe.Pointer(&count)), 0)
	if r != pdhMoreData {
		return nil, fmt.Errorf("energymeter: PdhGetRawCounterArray 0x%x", r)
	}
	buf := make([]byte, size)
	r, _, _ = pdhGetRawCounterArray.Call(m.counter, uintptr(unsafe.Pointer(&size)), uintptr(unsafe.Pointer(&count)), uintptr(unsafe.Pointer(&buf[0])))
	if r != 0 {
		return nil, fmt.Errorf("energymeter: PdhGetRawCounterArray 0x%x", r)
	}
	items := unsafe.Slice((*pdhRawCounterItem)(unsafe.Pointer(&buf[0])), count)
	s := Sample{}
	for _, it := range items {
		name := strings.ToLower(windows.UTF16PtrToString(it.name))
		s[name] = float64(it.firstValue) * 3.6e-9 // picowatt-hours to joules
	}
	return s, nil
}

func (m *meter) close() { pdhCloseQuery.Call(m.query) }
