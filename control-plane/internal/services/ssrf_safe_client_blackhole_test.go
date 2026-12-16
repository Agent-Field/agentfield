//go:build !windows

package services

import (
	"fmt"
	"net"
	"strconv"
	"syscall"
	"time"
)

// blackholeListener returns the host and port of a loopback TCP listener on
// 127.0.0.1 with a backlog of one that never accepts. Its single accept-queue
// slot is already occupied by the filler connection, so XNU drops the SYN of
// every further dial and the connect() hangs until its deadline. This gives
// the dialer tests an offline, deterministic "blackholed" address: no packet
// leaves the machine and the result never depends on host routing. Pass a
// port to share it with another listener, or "" to pick a free one.
//
// A backlog of 0 is not usable: XNU still completes further handshakes then,
// so the queue must be exactly one slot and already filled.
//
// The listener stays open (blackholed) for the rest of the test.
func blackholeListener(t interface {
	Fatalf(format string, args ...any)
	Cleanup(func())
}, port string) (host, out string) {
	host, out, err := blackholeListenerErr(t, port)
	if err != nil {
		t.Fatalf("%v", err)
	}
	return host, out
}

// blackholeListenerErr is blackholeListener returning the setup error instead
// of failing the test, so a caller that picks the port can retry with another
// one when the bind loses a race for that port number.
func blackholeListenerErr(t interface {
	Fatalf(format string, args ...any)
	Cleanup(func())
}, port string) (host, out string, err error) {
	fd, err := syscall.Socket(syscall.AF_INET, syscall.SOCK_STREAM, 0)
	if err != nil {
		return "", "", fmt.Errorf("blackhole: socket: %w", err)
	}
	fail := func(step string, err error) (string, string, error) {
		_ = syscall.Close(fd)
		return "", "", fmt.Errorf("blackhole: %s: %w", step, err)
	}

	portNo := 0
	if port != "" && port != "0" {
		portNo, err = strconv.Atoi(port)
		if err != nil {
			return fail("bad port "+port, err)
		}
	}
	if err := syscall.Bind(fd, &syscall.SockaddrInet4{Addr: [4]byte{127, 0, 0, 1}, Port: portNo}); err != nil {
		return fail("bind", err)
	}
	t.Cleanup(func() { syscall.Close(fd) })
	if err := syscall.Listen(fd, 1); err != nil {
		return fail("listen", err)
	}
	sa, err := syscall.Getsockname(fd)
	if err != nil {
		return fail("getsockname", err)
	}
	host, out = "127.0.0.1", strconv.Itoa(sa.(*syscall.SockaddrInet4).Port)

	// Occupy the only queue slot; the filler stays open until the test ends.
	filler, err := net.DialTimeout("tcp", net.JoinHostPort(host, out), 2*time.Second)
	if err != nil {
		t.Cleanup(func() { syscall.Close(fd) })
		return fail("filler dial", err)
	}
	t.Cleanup(func() { filler.Close() })
	return host, out, nil
}

// newLoopbackListener starts a TCP listener on [::1] at the given port that
// accepts and immediately closes every connection, so a dial to it succeeds
// instantly. port may be "0" to pick a free one.
func newLoopbackListener(t interface {
	Fatalf(format string, args ...any)
	Cleanup(func())
}, port string) {
	l, err := net.Listen("tcp6", net.JoinHostPort("::1", port))
	if err != nil {
		t.Fatalf("loopback listener: %v", err)
	}
	t.Cleanup(func() { l.Close() })
	go func() {
		for {
			c, err := l.Accept()
			if err != nil {
				return
			}
			go c.Close()
		}
	}()
}
