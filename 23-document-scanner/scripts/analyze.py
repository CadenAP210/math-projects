"""Every number in the README: agreement with OpenCV, page detection on the SmartDoc frames, the DLT
normalisation experiment, stitching against ground truth, and timings. Also builds the gallery the web page
shows. Writes results/*.png, results/metrics.json, data/web/metrics.json and data/web/gallery/.

    python3 scripts/analyze.py [--quick]

OpenCV is used here for three things only: reading the video files, writing JPEGs, and as the reference the
NumPy code is checked against.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scanner import detect as D  # noqa: E402
from scanner import filters as F  # noqa: E402
from scanner import homography as Hm  # noqa: E402
from scanner import metrics as M  # noqa: E402
from scanner import pipeline as P  # noqa: E402
from scanner import stitch as S  # noqa: E402
from scanner import threshold as T  # noqa: E402
from scanner import warp as W  # noqa: E402

QUICK = "--quick" in sys.argv
SMARTDOC = ROOT / "data/smartdoc/sampleDataset"
CLIPS = ["datasheet001", "letter001", "magazine001"]
PAGE_MM = (210.0, 297.0)
PHOTOS = ROOT / "data/photos"
WEB = ROOT / "data/web"
INK, RED, BLUE, OCHRE, GREY = "#3b2a1e", "#a8432a", "#2c4d7a", "#b07d2b", "#8f8578"


def ground_truth(name: str) -> dict[int, np.ndarray]:
    text = (SMARTDOC / f"input_sample_groundtruth/background00_gt/{name}.gt.xml").read_text()
    out = {}
    for m in re.finditer(r'<frame index="(\d+)" rejected="false">(.*?)</frame>', text, re.S):
        pts = {p[0]: (float(p[1]), float(p[2])) for p in re.findall(r'name="(\w+)" x="([\d.]+)" y="([\d.]+)"', m.group(2))}
        out[int(m.group(1))] = np.array([pts["tl"], pts["tr"], pts["br"], pts["bl"]])
    return out


def frames(name: str, step: int = 1):
    cap = cv2.VideoCapture(str(SMARTDOC / f"input_sample/background00/{name}.avi"))
    i = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            return
        i += 1  # the ground truth numbers frames from 1
        if (i - 1) % step == 0:
            yield i, bgr[..., ::-1].astype(float)


def frame(name: str, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(SMARTDOC / f"input_sample/background00/{name}.avi"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index - 1)
    ok, bgr = cap.read()
    return bgr[..., ::-1].astype(float)


def r(x, d=4):
    return float(round(float(x), d))


# ------------------------------------------------------------------------------------------------- OpenCV


def opencv_agreement() -> dict:
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur(rng.uniform(0, 255, (480, 640)), (0, 0), 1.0)
    k = rng.normal(size=(7, 7))
    out = {
        "filter2D": np.abs(F.correlate2d(img, k) - cv2.filter2D(img, cv2.CV_64F, k)).max(),
        "GaussianBlur": np.abs(F.gaussian_blur(img, 2.0) - cv2.GaussianBlur(img, (0, 0), 2.0)).max(),
        "Sobel": max(
            np.abs(F.sobel(img)[0] - cv2.Sobel(img, cv2.CV_64F, 1, 0)).max(),
            np.abs(F.sobel(img)[1] - cv2.Sobel(img, cv2.CV_64F, 0, 1)).max(),
        ),
    }
    u8 = np.clip(img, 0, 255).astype(np.uint8)
    ref = cv2.adaptiveThreshold(u8, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 25, 9) > 0
    out["adaptiveThreshold_mismatched_pixels"] = int((T.adaptive_mean(u8.astype(float), 25, 9, True) != ref).sum())
    src = np.array([[10, 20], [600, 35], [580, 470], [30, 430]], float)
    dst = np.array([[0, 0], [400, 0], [400, 560], [0, 560]], float)
    ref_H = cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    ours = Hm.dlt(src, dst)
    grid = rng.uniform(0, 640, (500, 2))
    out["getPerspectiveTransform_px"] = np.abs(Hm.apply(ours, grid) - Hm.apply(ref_H, grid)).max()
    Hw = Hm.dlt(np.array([[0, 0], [640, 0], [640, 480], [0, 480]], float), np.array([[20, 10], [610, 40], [630, 470], [5, 450]], float))
    ours_w = W.warp_perspective(img, Hw, (640, 480))
    ref_w = cv2.warpPerspective(img, Hw, (640, 480), flags=cv2.INTER_LINEAR)
    inside = cv2.erode((W.warp_perspective(np.ones_like(img), Hw, (640, 480)) == 1).astype(np.uint8), np.ones((5, 5))) > 0
    inside[:3] = inside[-3:] = False
    inside[:, :3] = inside[:, -3:] = False
    out["warpPerspective_mean"] = np.abs(ours_w - ref_w)[inside].mean()
    out["warpPerspective_max"] = np.abs(ours_w - ref_w)[inside].max()
    edges_ours, _, _ = F.canny(img, sigma=0, low=40, high=100)
    edges_ref = cv2.Canny(u8, 40, 100, L2gradient=True) > 0
    near = lambda m: F._dilate8(m)
    out["Canny_within_1px"] = min((edges_ours & near(edges_ref)).sum() / edges_ours.sum(), (edges_ref & near(edges_ours)).sum() / edges_ref.sum())
    return {k: (float(v) if not isinstance(v, int) else v) for k, v in out.items()}


# ----------------------------------------------------------------------------------------------- SmartDoc


def smartdoc() -> dict:
    step = 10 if QUICK else 1
    rows = []
    for name in CLIPS:
        gt = ground_truth(name)
        for i, rgb in frames(name, step):
            gray = F.to_gray(rgb)
            t0 = time.perf_counter()
            det = D.detect(gray)
            t_detect = time.perf_counter() - t0
            coarse = D.detect(gray, refine_sides=False)
            truth = gt[i]
            size, aspect, focal = P.output_size(det.corners, (1920, 1080))
            aspect_true, focal_true = Hm.aspect_ratio(truth, (1920, 1080))
            rows.append(
                {
                    "clip": name,
                    "frame": i,
                    "found": det.found,
                    "err": M.corner_errors(det.corners, truth).tolist(),
                    "err_coarse": M.corner_errors(coarse.corners, truth).tolist(),
                    "jaccard": M.smartdoc_jaccard(det.corners, truth, PAGE_MM),
                    "jaccard_coarse": M.smartdoc_jaccard(coarse.corners, truth, PAGE_MM),
                    "aspect": aspect,
                    "aspect_truth_corners": aspect_true,
                    "focal": focal,
                    "t_detect": t_detect,
                    **{f"t_{k}": v for k, v in det.timings.items()},
                }
            )
        print(f"  {name}: {sum(r_['clip'] == name for r_ in rows)} frames")
    worst = np.array([max(x["err"]) for x in rows])
    worst_c = np.array([max(x["err_coarse"]) for x in rows])
    allc = np.array([e for x in rows for e in x["err"]])
    jac = np.array([x["jaccard"] for x in rows])
    jac_c = np.array([x["jaccard_coarse"] for x in rows])
    aspects = np.array([x["aspect"] for x in rows])
    aspects_t = np.array([x["aspect_truth_corners"] for x in rows])
    focals = np.array([x["focal"] for x in rows if x["focal"] is not None])
    per_clip = {}
    for name in CLIPS:
        sel = [x for x in rows if x["clip"] == name]
        per_clip[name] = {
            "frames": len(sel),
            "jaccard_mean": r(np.mean([x["jaccard"] for x in sel])),
            "worst_corner_median_px": r(np.median([max(x["err"]) for x in sel]), 2),
        }
    a4 = PAGE_MM[0] / PAGE_MM[1]
    summary = {
        "frames": len(rows),
        "found": int(sum(x["found"] for x in rows)),
        "corner_median_px": r(np.median(allc), 2),
        "corner_mean_px": r(allc.mean(), 2),
        "corner_p95_px": r(np.percentile(allc, 95), 2),
        "worst_corner_median_px": r(np.median(worst), 2),
        "worst_corner_p95_px": r(np.percentile(worst, 95), 2),
        "frames_over_10px": int((worst > 10).sum()),
        "frames_over_20px": int((worst > 20).sum()),
        "coarse_worst_corner_median_px": r(np.median(worst_c), 2),
        "jaccard_mean": r(jac.mean()),
        "jaccard_median": r(np.median(jac)),
        "jaccard_min": r(jac.min()),
        "jaccard_coarse_mean": r(jac_c.mean()),
        "frames_jaccard_below_0_9": int((jac < 0.9).sum()),
        "aspect_true": r(a4),
        "aspect_median": r(np.median(aspects)),
        "aspect_rel_error_median": r(np.median(np.abs(aspects / a4 - 1))),
        "aspect_from_labelled_corners_median": r(np.median(aspects_t)),
        "aspect_from_labelled_corners_rel_error_median": r(np.median(np.abs(aspects_t / a4 - 1))),
        "focal_estimated_fraction": r(len(focals) / len(rows), 3),
        "focal_median_px": r(np.median(focals), 1) if len(focals) else None,
        "focal_iqr_px": [r(np.percentile(focals, 25), 1), r(np.percentile(focals, 75), 1)] if len(focals) else None,
        "time_detect_ms_median": r(1000 * np.median([x["t_detect"] for x in rows]), 1),
        "time_stage_ms_median": {
            k: r(1000 * np.median([x[f"t_{k}"] for x in rows]), 1) for k in ("resize", "search", "refine")
        },
        "per_clip": per_clip,
    }
    worst_rows = sorted(rows, key=lambda x: -max(x["err"]))[:4]
    summary["worst_frames"] = [{"clip": x["clip"], "frame": x["frame"], "worst_px": r(max(x["err"]), 1)} for x in worst_rows]
    return {"summary": summary, "rows": rows}


def plot_smartdoc(rows):
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.4))
    worst = np.array([max(x["err"]) for x in rows])
    worst_c = np.array([max(x["err_coarse"]) for x in rows])
    bins = np.linspace(0, 20, 41)
    ax[0].hist(np.minimum(worst_c, 19.9), bins, color=GREY, alpha=0.6, label="Hough only (480 px image)")
    ax[0].hist(np.minimum(worst, 19.9), bins, color=RED, alpha=0.85, label="after RANSAC refit at full size")
    ax[0].set_xlabel("worst corner error per frame (px at 1920×1080)")
    ax[0].set_ylabel("frames")
    ax[0].legend(frameon=False, fontsize=8)
    for name, c in zip(CLIPS, (INK, BLUE, OCHRE)):
        sel = [x for x in rows if x["clip"] == name]
        ax[1].plot([x["frame"] for x in sel], [x["jaccard"] for x in sel], color=c, lw=1, label=name)
    ax[1].set_ylim(0.9, 1.0)
    ax[1].set_xlabel("frame")
    ax[1].set_ylabel("SmartDoc Jaccard index")
    ax[1].legend(frameon=False, fontsize=8, loc="lower left")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "results/smartdoc.png", dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------------------- DLT experiment


def dlt_experiment() -> dict:
    rng = np.random.default_rng(0)
    trials = 60 if QUICK else 300
    out = []
    for W_, H_ in ((640, 480), (4000, 3000)):
        for n, noise in ((4, 0.0), (20, 1.0)):
            for solver in ("svd", "normal"):
                errs = {True: [], False: []}
                conds = {True: [], False: []}
                for _ in range(trials):
                    corners = np.array([[0, 0], [W_, 0], [W_, H_], [0, H_]], float)
                    H = Hm.dlt(corners, corners + rng.uniform(-0.15, 0.15, (4, 2)) * [W_, H_])
                    src = rng.uniform(0, 1, (n, 2)) * [W_, H_]
                    dst = Hm.apply(H, src) + rng.normal(0, noise, (n, 2))
                    test = rng.uniform(0, 1, (300, 2)) * [W_, H_]
                    for norm in (True, False):
                        H2 = Hm.dlt(src, dst, normalize=norm, solver=solver)
                        errs[norm].append(np.sqrt(((Hm.apply(H2, test) - Hm.apply(H, test)) ** 2).sum(1).mean()))
                        if norm:
                            T1, T2 = Hm.normalizer(src), Hm.normalizer(dst)
                            A = Hm.dlt_matrix(Hm.apply(T1, src), Hm.apply(T2, dst))
                        else:
                            A = Hm.dlt_matrix(src, dst)
                        conds[norm].append(np.linalg.cond(A))
                out.append(
                    {
                        "image": f"{W_}×{H_}",
                        "points": n,
                        "noise_px": noise,
                        "solver": solver,
                        "normalized_median_px": float(np.median(errs[True])),
                        "raw_median_px": float(np.median(errs[False])),
                        "raw_p90_px": float(np.percentile(errs[False], 90)),
                        "cond_normalized": float(np.median(conds[True])),
                        "cond_raw": float(np.median(conds[False])),
                    }
                )
    return {"trials": trials, "rows": out}


# ------------------------------------------------------------------------------------------------ stitching


def stitching() -> dict:
    """Pairs of SmartDoc frames: the page (and the table) is one plane, so the homography between two frames is
    known from the labelled corners. Compare it with the one RANSAC finds from features."""
    rows = []
    gaps = (15, 40, 80)
    starts = (1, 40) if QUICK else (1, 25, 50, 75)
    for name in CLIPS:
        gt = ground_truth(name)
        for gap in gaps:
            for a in starts:
                b = a + gap
                if b not in gt:
                    continue
                A, B = frame(name, a), frame(name, b)
                t0 = time.perf_counter()
                pair, _, H = S.stitch(A, B)
                dt = time.perf_counter() - t0
                if H is None:
                    rows.append({"clip": name, "a": a, "b": b, "ok": False})
                    continue
                err = M.corner_errors(Hm.apply(H, gt[b]), gt[a])
                inl = pair.inliers
                rows.append(
                    {
                        "clip": name,
                        "a": a,
                        "b": b,
                        "ok": True,
                        "matches": int(len(pair.matches)),
                        "inliers": int(inl.sum()),
                        "iterations": int(pair.iterations),
                        "page_corner_err_px": [float(e) for e in err],
                        "inlier_rms_px_small": float(
                            np.sqrt((Hm.symmetric_error(pair.H, pair.pts_b[pair.matches[inl, 1]], pair.pts_a[pair.matches[inl, 0]]) ** 2).mean())
                        ),
                        "time_s": dt,
                    }
                )
    ok = [x for x in rows if x["ok"]]
    errs = np.array([e for x in ok for e in x["page_corner_err_px"]])
    return {
        "pairs": len(rows),
        "registered": len(ok),
        "page_corner_err_median_px": r(np.median(errs), 2),
        "page_corner_err_p95_px": r(np.percentile(errs, 95), 2),
        "inlier_fraction_median": r(np.median([x["inliers"] / x["matches"] for x in ok]), 3),
        "ransac_iterations_median": int(np.median([x["iterations"] for x in ok])),
        "inlier_rms_px_median": r(np.median([x["inlier_rms_px_small"] for x in ok]), 3),
        "time_s_median": r(np.median([x["time_s"] for x in ok]), 3),
        "rows": rows,
    }


# ------------------------------------------------------------------------------------------------- gallery


def _save_jpeg(path: Path, rgb: np.ndarray, quality: int = 85):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    if img.ndim == 3:
        img = img[..., ::-1]
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, quality])


def _save_png(path: Path, gray: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.clip(np.round(gray), 0, 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 9])


def _load_photo(path: Path, max_side: int = 2400) -> tuple[np.ndarray, float]:
    """A phone photo, upright (cv2.imread applies the EXIF orientation), shrunk to max_side. Returns the image
    and the scale applied, so hand-marked corners in original pixels can be brought along."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    rgb = bgr[..., ::-1].astype(float)
    s = min(1.0, max_side / max(rgb.shape[:2]))
    if s < 1:
        rgb = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return rgb, s


def gallery() -> list[dict]:
    """Before-and-after pairs: the user's own photos first (if any), then SmartDoc frames. Each entry keeps the
    photo (for the page to rerun detection on), the corners found here, and the cleaned scan."""
    out_dir = WEB / "gallery"
    for old in out_dir.glob("*"):
        old.unlink()
    items = []
    labelled = {}
    lab_file = PHOTOS / "corners.json"
    if lab_file.exists():
        labelled = json.loads(lab_file.read_text())
    photos = sorted(p for p in PHOTOS.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")) if PHOTOS.exists() else []
    sources = [("photo", p.stem, p) for p in photos]
    for name, idx in (("letter001", 100), ("datasheet001", 60), ("magazine001", 120), ("magazine001", 20)):
        sources.append(("smartdoc", f"{name}-{idx}", (name, idx)))
    for kind, key, src in sources:
        if kind == "photo":
            rgb, s0 = _load_photo(src)
        else:
            rgb, s0 = frame(*src), 1.0
        h, w = rgb.shape[:2]
        t0 = time.perf_counter()
        scan = P.scan(rgb, mode="bw")
        total = time.perf_counter() - t0
        color = P.clean(scan.page, "color")
        stem = re.sub(r"[^a-z0-9-]+", "-", key.lower())
        # The page reruns detection on a 1600-px copy; corners are stored for that copy.
        s = min(1.0, 1600 / max(h, w))
        small = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else rgb
        _save_jpeg(out_dir / f"{stem}.jpg", small, 82)
        _save_png(out_dir / f"{stem}-bw.png", scan.output)
        _save_jpeg(out_dir / f"{stem}-color.jpg", color, 85)
        item = {
            "id": stem,
            "kind": kind,
            "label": key,
            "photo": f"gallery/{stem}.jpg",
            "bw": f"gallery/{stem}-bw.png",
            "color": f"gallery/{stem}-color.jpg",
            "photo_size": [int(small.shape[1]), int(small.shape[0])],
            "corners": ((scan.corners + 0.5) * s - 0.5).round(2).tolist(),
            "found": bool(scan.found),
            "out_size": list(scan.size),
            "aspect": r(scan.aspect),
            "focal": r(scan.focal * s, 1) if scan.focal else None,
            "time_ms": r(1000 * total, 1),
            "time_ms_stages": {k: r(1000 * v, 1) for k, v in scan.timings.items()},
            "source_px": [w, h],
        }
        truth = None
        if kind == "smartdoc":
            truth = ground_truth(src[0])[src[1]]
        elif key in labelled:
            # corners.json holds corners (tl, tr, br, bl) marked by hand in the original photo's pixels.
            truth = (np.array(labelled[key], float) + 0.5) * s0 - 0.5
        if truth is not None:
            item["corner_err_px"] = [r(e, 2) for e in M.corner_errors(scan.corners, truth)]
            item["jaccard"] = r(M.smartdoc_jaccard(scan.corners, truth, (1.0, 1.0)))
        items.append(item)
        print(f"  {key}: found={scan.found} {total * 1000:.0f} ms")
    return items


# --------------------------------------------------------------------------------------------- samples


def samples() -> list[dict]:
    """A few full-size frames (as JPEG) for the page's live detection demo, with their labelled corners."""
    out = []
    for name, idx in (("letter001", 30), ("datasheet001", 150), ("magazine001", 175)):
        rgb = frame(name, idx)
        stem = f"{name}-{idx}"
        _save_jpeg(WEB / "samples" / f"{stem}.jpg", rgb, 88)
        out.append({"id": stem, "src": f"samples/{stem}.jpg", "truth": ground_truth(name)[idx].round(2).tolist()})
    return out


def stitch_samples() -> list[str]:
    """Two frames of one clip, 120 frames apart, for the page's stitching demo (shrunk to 960 px)."""
    out = []
    for idx in (30, 150):
        rgb = cv2.resize(frame("magazine001", idx), (960, 540), interpolation=cv2.INTER_AREA)
        _save_jpeg(WEB / "samples" / f"stitch-{idx}.jpg", rgb, 85)
        out.append(f"samples/stitch-{idx}.jpg")
    return out


def label_error_figure(name: str, idx: int):
    """Crop around the worst corner of a frame: labelled outline in green, detected in red, 4x magnified."""
    rgb = frame(name, idx)
    gt = ground_truth(name)[idx]
    det = D.detect(F.to_gray(rgb))
    worst = int(np.argmax(M.corner_errors(det.corners, gt)))
    im = np.ascontiguousarray(rgb[..., ::-1].astype(np.uint8))
    x, y = gt[worst].astype(int)
    x0, y0 = max(x - 80, 0), max(y - 80, 0)
    crop = cv2.resize(im[y0 : y + 60, x0 : x + 80], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    for pts, colour in ((gt, (60, 160, 60)), (det.corners, (42, 67, 168))):
        q = np.round((pts - [x0, y0]) * 4 + 1.5).astype(np.int32)
        cv2.polylines(crop, [q.reshape(-1, 1, 2)], True, colour, 2)
    cv2.imwrite(str(ROOT / "results/label_error.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main():
    (ROOT / "results").mkdir(exist_ok=True)
    WEB.mkdir(parents=True, exist_ok=True)
    print("OpenCV agreement")
    cv = opencv_agreement()
    print(json.dumps(cv, indent=1))
    print("SmartDoc")
    sd = smartdoc()
    plot_smartdoc(sd["rows"])
    print(json.dumps(sd["summary"], indent=1))
    print("DLT normalisation")
    dl = dlt_experiment()
    for row in dl["rows"]:
        print(" ", row)
    print("Stitching")
    st = stitching()
    print({k: v for k, v in st.items() if k != "rows"})
    print("Gallery")
    gal = gallery()
    smp = samples()
    stitch_pair = stitch_samples()
    worst = sd["summary"]["worst_frames"][0]
    label_error_figure(worst["clip"], worst["frame"])
    metrics = {
        "opencv": cv,
        "smartdoc": sd["summary"],
        "dlt": dl,
        "stitch": {k: v for k, v in st.items() if k != "rows"},
        "gallery": gal,
        "samples": smp,
        "stitch_samples": stitch_pair,
    }
    (ROOT / "results/metrics.json").write_text(json.dumps({**metrics, "stitch_rows": st["rows"]}, indent=1))
    # The page also gets the per-frame errors for its chart.
    web = dict(metrics)
    web["smartdoc_frames"] = [
        {"clip": x["clip"], "frame": x["frame"], "worst": r(max(x["err"]), 2), "worst_coarse": r(max(x["err_coarse"]), 2), "jaccard": r(x["jaccard"], 5)}
        for x in sd["rows"]
    ]
    (WEB / "metrics.json").write_text(json.dumps(web))


if __name__ == "__main__":
    main()
