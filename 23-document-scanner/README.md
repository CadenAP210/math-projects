# Document scanner

A phone-photo document scanner written with NumPy only. It finds the page's four corners, straightens the page
into a flat rectangle and cleans it up like a flatbed scan:

- 2-D convolution, Gaussian blur, Sobel gradients and Canny edges, checked against OpenCV;
- a Hough transform for lines, with each pixel voting only near its own gradient direction, and a search over
  quadrilaterals for the page outline;
- RANSAC line fits on sub-pixel edge positions at full resolution, so shadows and clutter near a side don't drag it;
- the direct linear transform for the homography, solved by SVD with Hartley normalisation, and a measurement of
  when skipping the normalisation actually breaks;
- the page's true width-to-height ratio and the camera's focal length, recovered from the four corners alone;
- an inverse-mapping warp with bilinear interpolation;
- lighting correction and adaptive thresholding (local mean, Gaussian and Sauvola), plus a small PDF writer;
- the stretch goal: panorama stitching with Harris corners, patch descriptors, the ratio test and a RANSAC
  homography.

Open the demo by serving the repository root (`python3 serve.py`) and going to
<http://127.0.0.1:8765/23-document-scanner/web/>. Everything on the page runs this package in the browser with
Pyodide. You can take a photo, drag the corners, step through every stage of the corner search, click a pixel of
the scan to see where it came from, export a multi-page PDF, and stitch two photos.

```
scanner/
  filters.py     convolution, separable filters, Gaussian, Sobel, resizing, Canny (thinning and hysteresis)
  lines.py       Hough transform and peak picking, intersections, total least squares, RANSAC line fit
  detect.py      the page search: Hough candidates, quadrilateral scoring, sub-pixel RANSAC refinement
  homography.py  DLT, Hartley normalisation, reprojection error, RANSAC homography, aspect ratio and focal length
  warp.py        bilinear sampling, inverse-mapping perspective warp
  threshold.py   summed-area tables, adaptive mean, Gaussian and Sauvola thresholds, Otsu, lighting correction
  pdf.py         a PDF 1.4 writer for 1-bit, grey and colour pages
  pipeline.py    photo in, scan out
  metrics.py     polygon clipping, intersection over union, the SmartDoc score
  features.py    Harris corners, adaptive non-maximal suppression, MOPS descriptors, ratio-test matching
  stitch.py      registration and feathered blending
scripts/analyze.py   every number in this README; writes results/ and the page's data/web/
web/                 the page: index.html, app.css, main.js, and bridge.py (the Python entry points)
tests/               60 tests, many against OpenCV
```

`python3 -m pytest tests` runs the tests (about 3 seconds). `python3 scripts/analyze.py` reruns everything below
(about 4 minutes). OpenCV is used only in the tests and in `analyze.py`, as the reference and to read video
frames.

## The data

The SmartDoc 2015 competition (ICDAR 2015, Challenge 1) filmed pages on a desk with a phone and labelled the four
corners of the page in every frame. Its sample set has three clips (a datasheet, a letter and a magazine page,
all A4) with 588 labelled 1920 × 1080 frames, which is what the corner accuracy below is measured on. Details and
licence are in `data/ATTRIBUTION.md`.
The 21 MB download isn't committed: put `sampleDataset.tar.gz` from <https://zenodo.org/records/1230218>
in `data/smartdoc/` and extract it there before running `analyze.py`. The page only needs the small frames and
numbers already in `data/web/`.

## Finding the corners

The search runs on a copy shrunk to 480 pixels across:

1. Blur (σ = 1.6 px), take Sobel gradients and run Canny. Canny's high threshold is the 90th percentile of the
   thinned edge strengths, which adapts to dim photos.
2. Hough transform. A line is x cos θ + y sin θ = ρ, and every edge pixel votes for the (ρ, θ) of the lines
   through it. Here a pixel votes only for θ within 6° of its own gradient direction, which is the direction of
   the line's normal. That is 15 times less work, and a pixel on a vertical edge no longer votes for horizontal
   lines. The 14 strongest peaks, after suppressing neighbours, are the candidate sides.
3. Every two pairs of roughly parallel candidates form a quadrilateral. Each one is scored by how much of its
   outline lies on edges whose gradient is perpendicular to the side, times how consistently the brightness steps
   the same way across all four sides. A page is lighter (or darker) than the table all the way round, while rows
   of text step both ways and score near zero. Quadrilaterals under 4% of the frame or with a score under 0.4 are
   rejected; noise and wood-grain texture score below 0.2, real pages 1.2 to 2.6.
4. At full resolution, the edge pixels in a band around each side are moved to their sub-pixel position (the
   vertex of a parabola through the gradient magnitude across the edge) and the side is refitted with RANSAC:
   draw two points, count the points within 1.5 px of the line through them, keep the best line, and refit it to
   its inliers by total least squares. The corners are where the refitted sides meet.

On the 588 SmartDoc frames:

| | Hough only | After the RANSAC refit |
|---|---:|---:|
| Worst corner per frame, median | 5.7 px | 3.1 px |
| Any corner, median | | 1.8 px |
| 95% of corners within | | 4.0 px |
| SmartDoc score (mean) | 0.985 | 0.991 |
| Lowest frame | | 0.951 |

A page was found in all 588 frames. The SmartDoc score is the intersection over union of the found outline with
the labelled one, measured after mapping both onto the flat page, so 1 is perfect. Three frames have a corner off
by more than 10 px. Two of those (magazine frames 33 and 43, about 30 px) look like labelling errors.
`results/label_error.jpg` shows the corner magnified 4 times: the detected outline (red) runs along the visible
paper edge, and the labelled one (green) runs through the page's text margin. The labels were placed with colour
markers that were then painted out of the frames, so small slips are plausible, but I have counted these frames
as misses in every number above.

Detection takes a median of 99 ms per 1080p frame in desktop Python: 37 ms to shrink, 40 ms for edges, Hough
and the quadrilateral search, and 21 ms for the refit.

![Corner error per frame](results/smartdoc.png)

## The homography

A homography H is a 3 × 3 matrix, up to scale, with (u, v, 1) ∝ H (x, y, 1). It is the most general map that
sends straight lines to straight lines, so it relates a flat page to its photo. Multiplying out
u = (h₁x + h₂y + h₃) / (h₇x + h₈y + h₉), and the same for v, gives two linear equations in the nine entries per
point pair. Four corners give an 8 × 9 matrix A, and H is the null vector of A: the right singular vector for the
smallest singular value. With more than four pairs the same vector is the least-squares fit of the algebraic
error.

Hartley's advice is to translate and scale each point set to centroid 0 and mean distance √2 before building A,
because otherwise A mixes entries of size 1 and size 10⁶. I measured what that changes, over 300 random
homographies per row (errors are the RMS distance between where the fitted and true H send points across the
image):

| Image | Points | Solver | Normalised | Pixel coordinates | Worst 10%, pixel coordinates |
|---|---:|---|---:|---:|---:|
| 640 × 480 | 4 | SVD of A | 5 × 10⁻¹³ px | 1 × 10⁻¹⁰ px | 8 × 10⁻¹⁰ px |
| 640 × 480 | 4 | eigenvector of AᵀA | 1 × 10⁻¹¹ px | 0.001 px | 0.41 px |
| 4000 × 3000 | 4 | SVD of A | 3 × 10⁻¹² px | 5 × 10⁻⁹ px | 5 × 10⁻⁸ px |
| 4000 × 3000 | 4 | eigenvector of AᵀA | 1 × 10⁻¹⁰ px | 11 px | 300 px |
| 4000 × 3000 | 20, 1 px noise | SVD of A | 0.67 px | 0.67 px | 0.94 px |
| 4000 × 3000 | 20, 1 px noise | eigenvector of AᵀA | 0.66 px | 0.85 px | 1.7 px |

Normalising cuts A's condition number from about 2 × 10⁸ to about 30 on a 12-megapixel photo, but with the SVD
the answer barely changes: the SVD works on A directly, and its accuracy depends on the gap between the two
smallest singular values more than on the full spread. Taking the eigenvector of AᵀA instead, a common
shortcut, squares the condition number to about 10¹⁷, which double precision can't hold. Then four exact corners
on a phone photo give a homography that is 11 px off at the median and 300 px off in the worst tenth. So the
pitfall is real, but it shows up through the normal equations (or in single precision), and the scanner
normalises and uses the SVD.

### Width : height

The four corners also give the page's true shape. If the camera is a pinhole with focal length f and its
principal point at the image centre, the homography from the unit square to the photographed corners is
K [w r₁, h r₂, t] up to scale, with r₁ and r₂ perpendicular unit vectors. Writing h₁ and h₂ for its first two
columns and W = diag(1/f², 1/f², 1), perpendicularity says h₁ᵀ W h₂ = 0, which gives f, and then
w/h = √(h₁ᵀ W h₁ / h₂ᵀ W h₂). When opposite sides are parallel in the photo, f drops out and the scanner falls back
to the side lengths.

On the SmartDoc frames (A4, so w/h = 0.707), the ratio from the detected corners has a median of 0.708 and a
median error of 1.4%. From the hand-labelled corners the median error is 1.1%, so most of the error comes from
the corners being a pixel or two off, not from the method. The focal length came out at a median of 1,636 px
in the 98% of frames where perspective was strong enough to measure
it.

## Warping and cleaning up

The warp runs backwards. For each pixel of the scan, H⁻¹ gives the position in the photo it came from, and the
value there is blended from the four surrounding pixels with weights (1 − fx)(1 − fy), fx(1 − fy), (1 − fx)fy
and fx·fy. Pushing photo pixels forward instead leaves holes wherever the scan is stretched. The output size
follows the measured width-to-height ratio, with about as many pixels as the page covered in the photo.

For black and white, the scanner first estimates the paper's brightness everywhere: a morphological closing (a
local maximum, which erases strokes narrower than the window, then a local minimum of the same size) on a
quarter-size copy, then a wide blur. Dividing by it makes the paper uniformly white. Sauvola's threshold
T = m (1 + k (s/128 − 1)), from the local mean m and standard deviation s via two summed-area tables, then
separates ink from paper. Colour mode divides each channel by its own background estimate, which also removes a
colour cast. The edge cleanup that flatbed scanners do (blanking the outermost 0.6%) removes the thin dark frame
of table and shadow that otherwise lines the page.

`scanner/pdf.py` writes the pages into a PDF: black-and-white pages at 1 bit per pixel with zlib compression,
grey and colour pages at 8 bits per channel. Poppler's `pdfimages` reads the files back in the tests.

## Checked against OpenCV

| Function | OpenCV | Largest difference |
|---|---|---:|
| 2-D correlation | `filter2D` | 6 × 10⁻¹³ |
| Gaussian blur | `GaussianBlur` | 1 × 10⁻¹³ |
| Sobel | `Sobel` | 6 × 10⁻¹⁴ |
| Canny | `Canny` | 99.9% of edge pixels within 1 px |
| Four-point homography | `getPerspectiveTransform` | 3 × 10⁻¹³ px |
| Bilinear warp | `warpPerspective` | 0.13 grey levels mean, 0.96 max |
| Adaptive mean threshold | `adaptiveThreshold` | 0 pixels differ |
| Otsu | `threshold(THRESH_OTSU)` | same threshold |
| Convex polygon overlap | `intersectConvexConvex` | under 0.1% of the area |

Images are on a 0 to 255 scale. The warp differs slightly because OpenCV rounds its interpolation weights to
1/32 of a pixel. Canny differs because OpenCV works on 8-bit input and breaks ties in the thinning step
differently.

## Panorama stitching

Two photos of one flat surface, or two taken by turning the camera without moving it, differ by a homography, so
the same algebra joins them. Each photo is shrunk to 640 px; Harris corners (the corner response
det M − 0.05 (trace M)², where M is the smoothed outer product of the gradient) are spread out by adaptive
non-maximal suppression to 500 per photo; each corner is described by an 8 × 8 grid of samples spaced 5 px apart
and turned to its dominant gradient direction (the MOPS descriptor of Brown, Szeliski and Winder); and a match is
kept only if it is mutual and its nearest neighbour is clearly closer than the second nearest (Lowe's ratio test,
0.7). RANSAC fits the homography, with the number of draws set adaptively from the inlier fraction so far for 99.9%
confidence, and the photos are blended with weights that fall from 1 at each photo's centre to 0 at its edge.

The SmartDoc frames have a built-in check. The page and the desk are one plane, so the homography between two
frames of a clip is fixed by the labelled corners in each. Over 36 frame pairs 15 to 80 frames apart, every pair
was registered. Mapped through the stitching homography, the labelled page corners of one frame land a median of
1.9 px from where they are labelled in the other (95% within 6.3 px). A median of 54% of matches were inliers,
which took a median of 97 RANSAC draws, and stitching one pair took 0.67 s.

## The web page

The page runs the package in a Pyodide worker. A photo is shrunk to at most 1,600 px on its long side and sent to
Python once; corner drags, mode changes and the plates below reuse it. The plates show the scanner, each stage of
the corner search with real intermediate arrays, the DLT matrix with and without normalisation and its singular
values, a pixel-level view of the inverse warp, the threshold methods side by side, the SmartDoc results with a
gallery, and stitching. The design follows a Renaissance perspective treatise (Dürer's draughtsman drawing
through Alberti's veil is the homography done by hand): laid paper, sepia ink, red-chalk construction lines.

Browser timings vary with the machine. In Chrome on the same laptop, with the 1600 × 900 sample frames, finding
the page took 150 to 230 ms once Python had warmed up (about 1.4 s for the very first photo), and the warp and
black-and-white cleanup about 20 to 30 ms each for these small pages. The speed table on the page measures your
own browser.

## Limitations

- The page model is four straight sides. A curled page or a book spread is fitted with the best straight sides
  and comes out slightly bent; dewarping curved pages needs a different model.
- At least part of all four sides has to be visible against a background of different brightness. A white page
  on a white desk can fail; the scanner then falls back to the whole frame and the corners can be dragged by
  hand.
- Motion blur widens the page edge by up to 10 px in a few SmartDoc frames, and the refit then lands somewhere
  inside that blur.
- The aspect ratio assumes square pixels and a principal point at the image centre, true for phone cameras but
  not for a cropped photo.
- There is no OCR. Tesseract isn't installed here and can't be added, so the stretch goal is panorama stitching,
  the other option the brief gives.
- `analyze.py` reads JPEG and PNG photos; convert HEIC photos first.

## Bugs worth remembering

- Canny's automatic threshold on the crop around the page made the refit find no edge pixels at all on
  high-contrast pages: the text inside was much stronger than the page border, so the border fell below the 90th
  percentile. Each side now thresholds the thinned gradient in its own band.
- Canny marks whole pixels, so a fitted side was off by up to half a pixel, always outward or always inward
  depending on the sub-pixel position of the edge. The parabola refinement halved the median corner error on
  synthetic pages and took about 0.3 px off the SmartDoc median.
- Hysteresis used `>` for the high threshold, so on a clean synthetic image where every edge pixel had the same
  strength (equal to the 90th percentile), nothing was strong and no edges survived.
- Dividing by a lighting estimate from the grey image amplified a colour cast: lavender daylight turned the paper
  magenta. Each channel now gets its own estimate.
- A plain local maximum overestimates the background on steep lighting ramps (it takes its value from the brighter
  side). The closing (maximum, then minimum) fixed it.

## References

- R. Hartley, "In defense of the eight-point algorithm", *IEEE PAMI* 19(6), 1997, and R. Hartley and A. Zisserman,
  *Multiple View Geometry in Computer Vision*, 2nd ed., Cambridge, 2004 (chapter 4: the DLT and normalisation).
- J. Canny, "A computational approach to edge detection", *IEEE PAMI* 8(6), 1986.
- R. Duda and P. Hart, "Use of the Hough transformation to detect lines and curves in pictures", *CACM* 15(1), 1972.
- M. Fischler and R. Bolles, "Random sample consensus", *CACM* 24(6), 1981.
- Z. Zhang and L.-W. He, "Whiteboard scanning and image enhancement", *Digital Signal Processing* 17(2), 2007
  (the aspect ratio from four corners).
- J. Sauvola and M. Pietikäinen, "Adaptive document image binarization", *Pattern Recognition* 33(2), 2000.
- C. Harris and M. Stephens, "A combined corner and edge detector", Alvey Vision Conference, 1988.
- M. Brown, R. Szeliski and S. Winder, "Multi-image matching using multi-scale oriented patches", CVPR 2005.
- D. Lowe, "Distinctive image features from scale-invariant keypoints", *IJCV* 60(2), 2004.
- J.-C. Burie, J. Chazalon et al., "ICDAR2015 competition on smartphone document capture and OCR (SmartDoc)",
  ICDAR 2015.
