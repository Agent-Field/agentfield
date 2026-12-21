package middleware

import (
	"io"
	"net/http"
	"net/url"
	"regexp"
	"strings"
	"time"

	"github.com/Agent-Field/agentfield/control-plane/internal/logger"
	"github.com/gin-gonic/gin"
	"github.com/rs/zerolog"
)

// requestLogEvent picks the severity for a request log line from its response
// status: server errors are logged at ERROR, client errors at WARN and
// everything else at DEBUG. That keeps the default (info) output free of
// per-request noise while still surfacing failures without having to lower the
// level to debug.
//
// 404 is the exception among the 4xx: a request for a route that does not
// exist is the caller's problem, not an operator signal. Favicon probes,
// requests for /ui/ before the UI is built and internet background noise
// against a hosted control plane would otherwise raise a warning each, which
// is precisely the alert-level noise operators asked to be rid of. It is
// logged at INFO so it is still visible by default but never trips alerting
// keyed on level >= warn. All other 4xx stay at WARN.
func requestLogEvent(statusCode int) *zerolog.Event {
	switch {
	case statusCode >= http.StatusInternalServerError:
		return logger.Logger.Error()
	case statusCode == http.StatusNotFound:
		return logger.Logger.Info()
	case statusCode >= http.StatusBadRequest:
		return logger.Logger.Warn()
	default:
		return logger.Logger.Debug()
	}
}

// GinLogger replaces gin's default stdout logger. It emits one structured
// log line per request through the control-plane's zerolog logger, at a
// severity derived from the response status (see requestLogEvent). This keeps
// the default output free of the duplicated, overly verbose [GIN] lines that
// gin.Default() writes to stdout, without hiding failing requests.
func GinLogger() gin.HandlerFunc {
	return func(c *gin.Context) {
		start := time.Now()
		path := c.Request.URL.Path
		raw := redactSensitiveQuery(c.Request.URL.RawQuery)

		c.Next()

		latency := time.Since(start)
		clientIP := c.ClientIP()
		method := c.Request.Method
		statusCode := c.Writer.Status()
		errorMessage := c.Errors.ByType(gin.ErrorTypePrivate).String()

		if raw != "" {
			path = path + "?" + raw
		}

		requestLogEvent(statusCode).
			Str("client_ip", clientIP).
			Str("method", method).
			Str("path", path).
			Int("status", statusCode).
			Dur("latency", latency).
			Str("error", errorMessage).
			Msg("http_request")
	}
}

var ownerProofToken = regexp.MustCompile(`afo1\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+`)
var sensitiveHeaderLine = regexp.MustCompile(`(?mi)^((?:X-AgentField-Run-Owner-Proof|X-API-Key|X-Admin-Token|X-Connector-Token|Authorization):[ \t]*)[^\r\n]*`)
var queryFieldInDump = regexp.MustCompile(`[?&][^?&=\s]+=[^&\s]*`)

func isSensitiveQueryKey(key string) bool {
	return strings.EqualFold(key, "api_key") ||
		strings.EqualFold(key, "X-AgentField-Run-Owner-Proof") ||
		strings.EqualFold(key, "X-API-Key") ||
		strings.EqualFold(key, "X-Admin-Token") ||
		strings.EqualFold(key, "X-Connector-Token")
}

// redactSensitiveQuery keeps API keys, auth credentials, and owner proofs out
// of request logs. The query is retained verbatim apart from each sensitive
// credential's value.
func redactSensitiveQuery(raw string) string {
	if raw == "" {
		return ""
	}
	fields := strings.Split(raw, "&")
	for i, field := range fields {
		key, value, hasValue := strings.Cut(field, "=")
		if !hasValue || value == "" {
			continue
		}
		decodedKey, err := url.QueryUnescape(key)
		if err != nil {
			decodedKey = key
		}
		decodedValue, err := url.QueryUnescape(value)
		if err != nil {
			decodedValue = value
		}
		if isSensitiveQueryKey(decodedKey) || ownerProofToken.MatchString(decodedValue) {
			fields[i] = key + "=REDACTED"
		}
	}
	return strings.Join(fields, "&")
}

// GinRecovery keeps Gin's recovery behavior while redacting API keys, auth
// headers, and owner proofs from the request dump it can include with a panic.
func GinRecovery() gin.HandlerFunc {
	if gin.DefaultErrorWriter == nil {
		return gin.Recovery()
	}
	return gin.RecoveryWithWriter(sensitiveLogWriter{gin.DefaultErrorWriter})
}

type sensitiveLogWriter struct {
	dest io.Writer
}

func (w sensitiveLogWriter) Write(p []byte) (int, error) {
	safe := sensitiveHeaderLine.ReplaceAll(p, []byte("${1}REDACTED"))
	safe = queryFieldInDump.ReplaceAllFunc(safe, func(field []byte) []byte {
		// Preserve the leading ? or & and apply the same decoding rules as GinLogger.
		return []byte(string(field[:1]) + redactSensitiveQuery(string(field[1:])))
	})
	safe = ownerProofToken.ReplaceAll(safe, []byte("REDACTED"))
	n, err := w.dest.Write(safe)
	if err == nil && n != len(safe) {
		err = io.ErrShortWrite
	}
	if err != nil {
		return 0, err
	}
	return len(p), nil
}
