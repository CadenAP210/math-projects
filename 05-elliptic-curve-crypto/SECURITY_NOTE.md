# When ECDSA nonces go wrong

A short security note, the stretch goal of this project. **The code in this folder is for learning. It is not
constant-time, it has not been audited, and it should never protect real data.**

## Why the nonce is the whole key

An ECDSA signature is `r = (kG).x mod n` and `s = k⁻¹(z + r·d) mod n`. Rearranged,

    d = (s·k − z) / r   (mod n).

Anyone who learns the nonce `k` of a single signature can compute the private key `d` from public values. So `k`
has to be secret, uniformly random and never reused. ECDSA is unforgiving in this, and it fails in three ways.

1. **Reusing `k` exactly.** Two signatures with the same `k` share `r`. Subtracting the two `s` equations cancels
   `d` and gives `k = (z₁ − z₂)/(s₁ − s₂)`. `scripts/analyze.py` recovers a secp256k1 key this way in about 55
   microseconds.
2. **Predictable `k`.** If an attacker can guess the random number generator's output, they know `k`.
3. **Slightly biased `k`.** Even a few known bits per nonce are enough. Across many signatures, each one gives an
   approximate linear equation in `d`. Lattice reduction (LLL/BKZ) solves this "hidden number problem" and returns
   the key.

## Real failures

- **Sony PlayStation 3 (2010).** Sony signed its firmware with the same `k` every time. The fail0verflow group
  showed at the 27th Chaos Communication Congress that two signatures were enough to compute Sony's private signing
  key. That let anyone sign code the console would run. This is case 1, exactly the demo on the web page.
- **Android Bitcoin wallets (2013).** A flaw in Android's `SecureRandom` let several wallet apps produce repeated
  nonces. Anyone scanning the public blockchain for repeated `r` values could take the coins. The fix was to rotate
  every affected key.
- **Blockchain.info (2014).** A change in an external randomness source left the web wallet's generator producing
  repeated values. Coins were again recovered from duplicate `r`s on the public ledger. The blockchain is a
  permanent, public list of signatures, so these mistakes can be found at any time afterwards.
- **"Biased Nonce Sense" (Breitner and Heninger, 2019).** A lattice search over every Bitcoin and Ethereum
  signature found hundreds of keys whose nonces were too short or shared bits with the key or message. Nobody had
  reused a nonce outright, but bias was enough. This is case 3.
- **Minerva and TPM-Fail (2019–2020).** Smart cards, libraries (libgcrypt, wolfSSL, Crypto++ and others) and the
  trusted platform modules in many PCs took slightly longer to sign when the nonce had more bits. Timing a few
  thousand signatures leaked the top bits of each nonce, and lattice reduction recovered the keys, in one case
  over a network. Python's big integers have the same kind of key-dependent timing, which is one reason this
  project is educational only.
- **PuTTY, CVE-2024-31497 (2024).** PuTTY made its NIST P-521 nonces deterministic in a home-grown way that
  always left the top 9 bits zero. About 60 signatures, which a hostile SSH server could collect, were enough to
  recover a user's private key.

## A related failure in verification

**Java's "psychic signatures", CVE-2022-21449 (2022).** Java 15–18 skipped the check that `r` and `s` are
nonzero. The signature `r = s = 0` then verified for every message under every public key. The range check in
`ecc/ecdsa.py`'s `verify` exists for this reason, and `tests/test_ecdsa.py` tests it.

## What fixes it

- **Deterministic nonces (RFC 6979).** Derive `k` from an HMAC of the private key and the message hash. Different
  messages get unrelated nonces, the same message gets the same signature, and the system random number generator
  is never involved. This project signs this way by default and matches the RFC's published vectors.
- **Hedged nonces.** BIP-340 Schnorr, the stretch goal here, mixes fresh randomness into a hash of the key and the
  message. A broken random source then falls back to deterministic behaviour instead of repeating `k`. This guards
  against fault attacks that exploit purely deterministic signing.
- **Constant-time arithmetic.** It closes the timing channel behind Minerva and TPM-Fail. A Montgomery ladder (in
  `ecc/curve.py`) gives the right *sequence* of operations, but only fixed-width field arithmetic makes each
  operation take the same time.
- **Strict parsing and validation.** Reject non-canonical DER, out-of-range `r` and `s`, and public points that
  are not on the curve. The Wycheproof suite in `tests/vectors/` tests exactly these.

The lesson of this project is that the mathematics is sound and the failures are in the details around it.
Using a well-reviewed library such as libsecp256k1, BoringSSL or a platform's own crypto API is the safe default.
