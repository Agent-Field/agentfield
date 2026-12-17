package didkey

import (
	"crypto/ed25519"
	"encoding/base64"
	"fmt"
	"strings"
)

const (
	didKeyPrefix = "did:key:z"
	// MaxEncodedKeyLength caps the encoded key payload (after "did:key:z") before
	// decoding. An Ed25519 multicodec key is 46 chars in raw base64url or 47 chars
	// in base58btc (48 chars including the leading 'z'). Rejecting oversized
	// payloads up front prevents quadratic CPU work in base58btc decoding.
	MaxEncodedKeyLength = 64
	base58BTCAlphabet   = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
)

// DecodeEd25519PublicKey extracts the 32-byte Ed25519 public key from a
// did:key:z... identifier. It accepts both standard W3C multibase base58btc
// (0xed01 || 32-byte pubkey) and AgentField's strict raw base64url encoding.
func DecodeEd25519PublicKey(did string) (ed25519.PublicKey, error) {
	if !strings.HasPrefix(did, didKeyPrefix) {
		return nil, fmt.Errorf("not a did:key identifier")
	}
	encoded := strings.TrimPrefix(did, didKeyPrefix)
	if encoded == "" {
		return nil, fmt.Errorf("empty did:key payload")
	}
	if len(encoded) > MaxEncodedKeyLength {
		return nil, fmt.Errorf("did:key encoded key length %d exceeds maximum %d", len(encoded), MaxEncodedKeyLength)
	}
	if raw, err := decodeBase58BTC(encoded); err == nil && isEd25519Multicodec(raw) {
		return ed25519.PublicKey(raw[2:]), nil
	}
	raw, err := base64.RawURLEncoding.Strict().DecodeString(encoded)
	if err != nil {
		return nil, fmt.Errorf("invalid did:key encoding: %w", err)
	}
	if !isEd25519Multicodec(raw) {
		return nil, fmt.Errorf("did:key does not encode an Ed25519 public key")
	}
	return ed25519.PublicKey(raw[2:]), nil
}

func isEd25519Multicodec(raw []byte) bool {
	return len(raw) == 2+ed25519.PublicKeySize && raw[0] == 0xed && raw[1] == 0x01
}

func decodeBase58BTC(input string) ([]byte, error) {
	if input == "" {
		return nil, fmt.Errorf("empty base58btc input")
	}
	if len(input) > MaxEncodedKeyLength {
		return nil, fmt.Errorf("base58btc input length %d exceeds maximum %d", len(input), MaxEncodedKeyLength)
	}
	var table [256]int8
	for i := range table {
		table[i] = -1
	}
	for i := 0; i < len(base58BTCAlphabet); i++ {
		table[base58BTCAlphabet[i]] = int8(i)
	}

	leadingZeros := 0
	for leadingZeros < len(input) && input[leadingZeros] == '1' {
		leadingZeros++
	}

	size := (len(input)-leadingZeros)*733/1000 + 1
	buf := make([]byte, size)
	length := 0
	for i := leadingZeros; i < len(input); i++ {
		val := table[input[i]]
		if val < 0 {
			return nil, fmt.Errorf("invalid base58btc character %q", input[i])
		}
		carry := int(val)
		j := 0
		for k := size - 1; (carry != 0 || j < length) && k >= 0; k, j = k-1, j+1 {
			carry += 58 * int(buf[k])
			buf[k] = byte(carry % 256)
			carry /= 256
		}
		length = j
	}

	start := size - length
	for start < size && buf[start] == 0 {
		start++
	}
	out := make([]byte, leadingZeros+(size-start))
	copy(out[leadingZeros:], buf[start:])
	return out, nil
}
