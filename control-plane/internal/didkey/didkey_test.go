package didkey

import (
	"crypto/ed25519"
	"encoding/base64"
	"encoding/hex"
	"math/big"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func encodeBase58BTC(input []byte) string {
	num := new(big.Int).SetBytes(input)
	base := big.NewInt(58)
	mod := new(big.Int)
	var out []byte
	for num.Sign() > 0 {
		num.DivMod(num, base, mod)
		out = append(out, base58BTCAlphabet[mod.Int64()])
	}
	for _, b := range input {
		if b != 0 {
			break
		}
		out = append(out, '1')
	}
	for i, j := 0, len(out)-1; i < j; i, j = i+1, j-1 {
		out[i], out[j] = out[j], out[i]
	}
	return string(out)
}

func TestDecodeEd25519PublicKey_ValidFormatsAndVectors(t *testing.T) {
	// Official W3C Ed25519 did:key vector (all-zero 32-byte seed).
	zeroPriv := ed25519.NewKeyFromSeed(make([]byte, ed25519.SeedSize))
	zeroPub := zeroPriv.Public().(ed25519.PublicKey)
	wantZeroHex, err := hex.DecodeString("3b6a27bcceb6a42d62a3a8d02a6f0d73653215771de243a63ac048a18b59da29")
	require.NoError(t, err)
	require.Equal(t, wantZeroHex, []byte(zeroPub))

	const w3cVector = "did:key:z6MkiTBz1ymuepAQ4HEHYSF1H8quG5GLVVQR3djdX3mDooWp"
	got, err := DecodeEd25519PublicKey(w3cVector)
	require.NoError(t, err)
	require.Equal(t, zeroPub, got)

	// AgentField base64url form for the same key.
	mc := append([]byte{0xed, 0x01}, zeroPub...)
	afDID := "did:key:z" + base64.RawURLEncoding.EncodeToString(mc)
	gotAF, err := DecodeEd25519PublicKey(afDID)
	require.NoError(t, err)
	require.Equal(t, zeroPub, gotAF)

	// Base58 leading-zero handling in decodeBase58BTC.
	raw, err := decodeBase58BTC(encodeBase58BTC([]byte{0x00, 0x00, 0x01, 0x02}))
	require.NoError(t, err)
	require.Equal(t, []byte{0x00, 0x00, 0x01, 0x02}, raw)
}

func TestDecodeEd25519PublicKey_RejectsMalformedAndMutantInputs(t *testing.T) {
	seed := make([]byte, ed25519.SeedSize)
	for i := range seed {
		seed[i] = byte(i + 7)
	}
	pub := ed25519.NewKeyFromSeed(seed).Public().(ed25519.PublicKey)
	mc := append([]byte{0xed, 0x01}, pub...)

	// Missing prefix / empty payload.
	_, err := DecodeEd25519PublicKey("did:web:example.com")
	require.Error(t, err)
	_, err = DecodeEd25519PublicKey("did:key:z")
	require.Error(t, err)
	_, err = decodeBase58BTC("")
	require.Error(t, err)
	_, err = decodeBase58BTC(strings.Repeat("6", MaxEncodedKeyLength+1))
	require.Error(t, err)

	// Invalid characters in both encodings.
	_, err = DecodeEd25519PublicKey("did:key:z%%%invalid")
	require.Error(t, err)

	// Wrong multicodec prefixes (secp256k1, X25519, wrong Ed25519 second byte).
	for _, prefix := range [][]byte{{0xe7, 0x01}, {0xec, 0x01}, {0xed, 0x02}} {
		bad := append(append([]byte{}, prefix...), pub...)
		_, err = DecodeEd25519PublicKey("did:key:z" + encodeBase58BTC(bad))
		require.Error(t, err)
		_, err = DecodeEd25519PublicKey("did:key:z" + base64.RawURLEncoding.EncodeToString(bad))
		require.Error(t, err)
	}

	// Exact key-length checks: 31-byte and 33-byte keys must fail in both encodings.
	short31 := append([]byte{0xed, 0x01}, pub[:31]...)
	long33 := append([]byte{0xed, 0x01}, append(append([]byte{}, pub...), 0xff)...)
	for _, raw := range [][]byte{short31, long33} {
		_, err = DecodeEd25519PublicKey("did:key:z" + encodeBase58BTC(raw))
		require.Error(t, err)
		_, err = DecodeEd25519PublicKey("did:key:z" + base64.RawURLEncoding.EncodeToString(raw))
		require.Error(t, err)
	}

	// Strict raw base64url rejects non-canonical trailing bits.
	afEncoded := base64.RawURLEncoding.EncodeToString(mc)
	const b64Alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
	lastIdx := strings.IndexByte(b64Alphabet, afEncoded[len(afEncoded)-1])
	require.GreaterOrEqual(t, lastIdx, 0)
	require.Equal(t, 0, lastIdx&0x0f)
	nonCanonical := "did:key:z" + afEncoded[:len(afEncoded)-1] + string(b64Alphabet[lastIdx|0x01])
	_, err = DecodeEd25519PublicKey(nonCanonical)
	require.Error(t, err)
}

func TestDecodeEd25519PublicKey_RejectsOversizedPayloadQuickly(t *testing.T) {
	// Boundary: 65 chars (> MaxEncodedKeyLength) is refused immediately.
	_, err := DecodeEd25519PublicKey("did:key:z" + strings.Repeat("6", MaxEncodedKeyLength+1))
	require.Error(t, err)

	// 80 KB and 200 KB attacker-supplied payloads are refused in microseconds.
	for _, size := range []int{80 * 1024, 200 * 1024} {
		oversized := "did:key:z" + strings.Repeat("6", size)
		start := time.Now()
		_, err := DecodeEd25519PublicKey(oversized)
		elapsed := time.Since(start)
		require.Error(t, err)
		require.Less(t, elapsed, 50*time.Millisecond, "size=%d took %v", size, elapsed)
	}
}
