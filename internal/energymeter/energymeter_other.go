//go:build !windows

package energymeter

type meter struct{}

func open() (*meter, error)            { return nil, ErrUnavailable }
func (m *meter) read() (Sample, error) { return nil, ErrUnavailable }
func (m *meter) close()                {}
