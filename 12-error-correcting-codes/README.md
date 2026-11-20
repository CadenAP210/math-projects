# Error-correcting codes: Reed–Solomon, QR, LDPC and polar

Error correction built from the field arithmetic up, in Python and NumPy:

- arithmetic in GF(2⁸), the 256-element field every QR code and CD uses;
- Reed–Solomon encoding and decoding with Berlekamp–Massey, Chien search and Forney's formula, correcting
  errors and erasures together;
- a QR code writer (versions 1–10, all four levels) and a reader for module grids and for photographs taken
  at an angle;
- an LDPC code with belief-propagation decoding and a polar code with successive cancellation, measured on a
  noisy channel against Shannon's limit.

No coding library is used except in the tests, where segno (a QR writer) and OpenCV (a QR reader) are
independent checks.

![Bit error rate against signal to noise for each code, with the Shannon limit](results/ber_curves.png)

## Results

| Check | Result |
|---|---|
| Reed–Solomon known answers | the ISO 18004 example and "HELLO WORLD" at level M give the published check bytes |
| Reed–Solomon decoding | any mix of e errors and f erasures with 2e + f ≤ n − k corrected, over thousands of random words |
| QR symbols against segno | **120 of 120** symbols in byte, numeric and alphanumeric mode rebuilt module for module |
| QR symbols written here, read by OpenCV | at least 37 of 40 in the test set |
| Photo reader, simulated photos up to tilt 0.2 | **100%**, with or without a coffee stain (OpenCV: 90–95%) |
| Photo reader at tilt 0.3 | **97.5%** clean, **92.5%** stained (OpenCV: 85% and 72.5%) |
| Photo reader speed | about **85 ms** a photo, CPython on one core |
| QR area a disc of ink can cover, still read 9 times in 10 | L **4%**, M **10%**, Q **14%**, H **18%** |
| Eb/N0 for a bit error rate of 10⁻⁵ | no code **9.6 dB**, Reed–Solomon (255, 223) **6.5 dB**, polar N = 1024 **3.9 dB**, LDPC n = 1008 **2.6 dB** |
| Shannon limit at rate ½ | **0 dB**; **0.19 dB** if the inputs must be ±1, so LDPC sits about 2.4 dB from it |

Tests: 286 pass. The 10⁻⁵ figures for the three codes are extrapolated a short way past the last point with
enough failed frames to trust.

The ink-disc levels sit below the nominal 7/15/25/30%. A disc also covers format and timing modules, and it cuts
codewords at their edges, so it spoils more bytes than its area alone suggests.

![How much of a QR symbol each level survives](results/qr_damage.png)

## How it works

1. **The field** (`codes/gf256.py`). Bytes are polynomials over GF(2) taken modulo x⁸ + x⁴ + x³ + x² + 1
   (0x11d). Addition is XOR. Multiplication goes through log and antilog tables of the generator α = 2.
2. **Reed–Solomon** (`codes/rs.py`).
   - **Encoding.** The message is a polynomial; the check bytes are its remainder modulo
     g(x) = (x − α⁰)(x − α¹)…(x − α^(n−k−1)). The codeword is then divisible by g, so it vanishes at each αʲ.
   - **Syndromes.** Evaluating the received word at those roots gives zero for a clean word. Otherwise the values
     depend only on the error positions and sizes.
   - **Locator.** Berlekamp–Massey finds the shortest linear recurrence that produces the syndromes. Its
     polynomial Λ(x) has one root for each damaged position. Known gaps (erasures) seed the algorithm with
     their own locator, which is why a gap costs half as much as an unknown error.
   - **Positions and values.** Chien search tries every position as a root of Λ. Forney's formula,
     Ω(X⁻¹)/Λ′(X⁻¹), gives the size of each error.
3. **QR codes** (`codes/qr.py`). The writer splits the data into blocks, adds Reed–Solomon check bytes per block
   and interleaves them. It then walks the two-column zigzag around the fixed patterns, tries all eight masks
   and keeps the one with the lowest penalty score. Format and version information carry their own BCH
   protection, so the reader picks the nearest valid codeword. The reader returns a report for every block, and
   modules it isn't sure of mark their codewords as erasures.
4. **Reading a photo** (`codes/reader.py`).
   - **Threshold.** Each pixel is compared with the mean of its neighbourhood, computed from an integral image, so
     uneven light doesn't matter.
   - **Finders.** Rows are scanned for dark–light–dark–light–dark runs in the ratio 1 : 1 : 3 : 1 : 1, confirmed
     down the column, and clustered. The cross product of the three finders fixes their order. Module size is
     corrected for rotation.
   - **The fourth corner.** Three points fix an affine map, but perspective needs a fourth. The reader searches
     for the corner whose homography reproduces the most known modules: timing patterns, alignment patterns and
     the quiet zone. The search runs coarse to fine over the best few basins. A sharpness term breaks ties
     between maps that fit equally well.
5. **LDPC** (`codes/ldpc.py`). A Gallager (3, 6) parity-check matrix, with short 4-cycles removed by swapping
   columns. The generator comes from Gaussian elimination over GF(2). Decoding is sum-product belief propagation
   in the log-tanh domain, vectorised over edges and over frames.
6. **Polar codes** (`codes/polar.py`). Bhattacharyya parameters, tracked in log space, rank the 1024 synthetic
   channels; the 512 best carry data. The successive-cancellation decoder walks the butterfly tree using the
   exact f rule (min-sum plus its log correction) and skips all-frozen subtrees.
7. **The channel** (`codes/channel.py`). Uncoded BPSK error rate, the BPSK-input capacity by Gauss–Hermite
   quadrature, and both Shannon limits by bisection.

## Bugs worth remembering

- **segno pads differently.** The first whole-symbol comparison with segno failed on some symbols. segno always
  appends at least one padding bit, so when the terminator already ends on a byte boundary it adds a stray zero
  byte before the 0xEC/0x11 padding; ISO 18004 §7.4.10 pads only when the stream doesn't end on a boundary.
  Both symbols decode to the same text. The test now gives segno's own codewords to our placement and masking code
  and compares the symbols module for module.
- **The fourth corner was 10–14 modules from the guess.** At strong tilt, the corner predicted from the other
  three is far off, and the first search window was too small. The window now scales with symbol size, and the
  fit leaves out the finder modules, which match under any map and diluted the score.
- **Version 1 had a plateau.** With few fixed modules, many maps fit equally well. A sharpness score breaks the
  tie, measured as how far sampled module centres sit from the threshold.
- **Rotation inflated module size.** Run lengths along a pixel row grow with 1/cos θ. Scaling by
  max(|cos θ|, |sin θ|) fixed the version guess at 30–60°.
- **An apparent polar error floor was noise.** A handful of failed frames had been read as a floor. Points are
  now simulated until they collect enough failed frames, and the plots drop points with fewer than five. The
  10⁻⁵ crossing is fitted over the last three trusted points, because two can be nearly level by chance.
- **The page waited behind LDPC.** Damage on the label is decoded on the page's main Python worker. When that
  worker also ran the channel demo, each drag waited seconds for a decode. The channel demo now runs on separate
  workers (`sharePrimary: false` in `shared/runtime.js`).

## Run it

```bash
pip install numpy pytest matplotlib opencv-python segno
python -m pytest                    # 286 tests, about 8 s
python scripts/analyze.py           # BER curves, damage and photo studies, results/, about 5 minutes
python scripts/analyze.py --replot  # redraw plots and metrics from the saved measurements
python scripts/make_vectors.py      # regenerate tests/vectors/segno_qr.json
```

The web page runs the same code in the browser through Pyodide. Serve the repository root, then open
`12-error-correcting-codes/web/`:

```bash
python3 serve.py    # from the repository root; like http.server, but never serves stale files
```
