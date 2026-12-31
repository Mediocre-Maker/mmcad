//! Distances between two label images. Everything here is in pixels.

use crate::raster::Label;
use std::collections::BTreeMap;

/// Indices (`y * size + x`) of the pixels that form a contour, in raster order.
pub type Contour = Vec<usize>;

fn neighbours(i: usize, n: usize) -> [Option<usize>; 4] {
    let (x, y) = (i % n, i / n);
    [(x > 0).then(|| i - 1), (x + 1 < n).then(|| i + 1), (y > 0).then(|| i - n), (y + 1 < n).then(|| i + n)]
}

/// Part of the image as `[left, top, right, bottom]`; right and bottom lie just outside.
pub type Window = [usize; 4];

pub fn within(w: &Window, i: usize, n: usize) -> bool {
    (w[0]..w[2]).contains(&(i % n)) && (w[1]..w[3]).contains(&(i / n))
}

/// Figure pixels that touch an empty pixel. A `window` cuts through the figure on purpose, so its
/// own border is not a contour. Without one the image border is.
pub fn outline(labels: &[Label], n: usize, window: Option<&Window>) -> Contour {
    let open = |q: Option<usize>| match (q, window) {
        (None, w) => w.is_none(),
        (Some(q), Some(w)) if !within(w, q, n) => false,
        (Some(q), _) => labels[q] == 0,
    };
    (0..labels.len()).filter(|&i| labels[i] != 0 && neighbours(i, n).into_iter().any(open)).collect()
}

/// For every two labels that touch, the pixels of the lower label that touch the higher one.
pub fn boundaries(labels: &[Label], n: usize) -> BTreeMap<(Label, Label), Contour> {
    let mut out: BTreeMap<(Label, Label), Contour> = BTreeMap::new();
    for (i, &a) in labels.iter().enumerate().filter(|(_, &a)| a != 0) {
        for b in neighbours(i, n).into_iter().flatten().map(|q| labels[q]).filter(|&b| b > a) {
            let set = out.entry((a, b)).or_default();
            if set.last() != Some(&i) {
                set.push(i);
            }
        }
    }
    out
}

/// Squared distance from every pixel of a `w` x `h` image to the nearest pixel of `set` (exact,
/// integer only). Two passes: distance along columns, then the lower envelope of parabolas along rows.
fn distance2(set: impl Iterator<Item = usize>, w: usize, h: usize) -> Vec<i64> {
    let far = (w + h) as i64;
    let mut col = vec![far; w * h];
    for i in set {
        col[i] = 0;
    }
    for i in w..w * h {
        col[i] = col[i].min(col[i - w] + 1);
    }
    for i in (0..w * h - w).rev() {
        col[i] = col[i].min(col[i + w] + 1);
    }
    let mut out = vec![0i64; w * h];
    // Envelope as (column of the parabola, first x where it is lowest).
    let mut env: Vec<(i64, i64)> = Vec::with_capacity(w);
    for (g, row) in col.chunks_exact(w).zip(out.chunks_exact_mut(w)) {
        let f = |x: i64, c: i64| (x - c) * (x - c) + g[c as usize] * g[c as usize];
        env.clear();
        for u in 0..w as i64 {
            while env.last().is_some_and(|&(c, from)| f(from, c) > f(from, u)) {
                env.pop();
            }
            match env.last() {
                None => env.push((u, 0)),
                Some(&(c, _)) => {
                    let (gu, gc) = (g[u as usize], g[c as usize]);
                    let from = 1 + (u * u - c * c + gu * gu - gc * gc).div_euclid(2 * (u - c));
                    if from < w as i64 {
                        env.push((u, from));
                    }
                }
            }
        }
        let mut k = env.len();
        for x in (0..w as i64).rev() {
            while env[k - 1].1 > x {
                k -= 1;
            }
            row[x as usize] = f(x, env[k - 1].0);
        }
    }
    out
}

pub struct Gap {
    pub mean: f64,
    pub max: f64,
    /// Contour pixel that lies farthest from the other contour.
    pub at: usize,
}

/// Smallest window that holds both contours. Nearest pixels never lie outside of it.
pub fn span(a: &Contour, b: &Contour, n: usize) -> Window {
    a.iter().chain(b).fold([n, n, 0, 0], |s, &i| {
        let (x, y) = (i % n, i / n);
        [s[0].min(x), s[1].min(y), s[2].max(x + 1), s[3].max(y + 1)]
    })
}

/// Symmetric distance between two contours: the mean of both directions, and the larger of both maxima.
pub fn gap(a: &Contour, b: &Contour, n: usize) -> Option<Gap> {
    if a.is_empty() || b.is_empty() {
        return None;
    }
    let [x0, y0, x1, y1] = span(a, b, n);
    let (w, h) = (x1 - x0, y1 - y0);
    let local = |i: usize| (i / n - y0) * w + i % n - x0;
    let one_way = |from: &Contour, to: &Contour| {
        let d2 = distance2(to.iter().map(|&i| local(i)), w, h);
        let (mut sum, mut worst, mut at) = (0.0, -1, 0);
        for &i in from {
            let d = d2[local(i)];
            sum += (d as f64).sqrt();
            if d > worst {
                (worst, at) = (d, i);
            }
        }
        (sum / from.len() as f64, worst, at)
    };
    let (ab, ba) = (one_way(a, b), one_way(b, a));
    let (worst, at) = if ba.1 > ab.1 { (ba.1, ba.2) } else { (ab.1, ab.2) };
    Some(Gap { mean: (ab.0 + ba.0) * 0.5, max: (worst as f64).sqrt(), at })
}

/// Pixels of one region: in both images, in the reference and in the model.
#[derive(Clone, Copy, Default)]
pub struct Overlap {
    pub both: usize,
    pub r: usize,
    pub m: usize,
}

/// The overlap of every label below `labels`. Entry 0 is the whole figure.
pub fn overlaps(r: &[Label], m: &[Label], labels: usize) -> Vec<Overlap> {
    let mut out = vec![Overlap::default(); labels];
    for (&a, &b) in r.iter().zip(m) {
        // Empty pixels are counted as well; the figure is worked out from them below.
        out[a as usize].r += 1;
        out[b as usize].m += 1;
        out[a as usize].both += usize::from(a == b);
    }
    let (empty, all) = (out[0], r.len());
    out[0] = Overlap { both: all + empty.both - empty.r - empty.m, r: all - empty.r, m: all - empty.m };
    out
}

/// Where each region begins and ends: `[left, right, top, bottom]`, right and bottom just outside.
/// On each side the outermost hundredth of the pixels is left out, so a stray pixel moves nothing.
pub fn extents(img: &[Label], n: usize, labels: usize) -> Vec<Option<[usize; 4]>> {
    let (mut cols, mut rows) = (vec![0usize; n * labels], vec![0usize; n * labels]);
    for (i, &l) in img.iter().enumerate() {
        cols[l as usize * n + i % n] += 1;
        rows[l as usize * n + i / n] += 1;
    }
    let ends = |counts: &[usize]| {
        let stray = counts.iter().sum::<usize>() / 100;
        let past = |seen: &mut usize, c: &usize| {
            *seen += c;
            Some(*seen > stray)
        };
        let first = counts.iter().scan(0, past).position(|p| p)?;
        Some([first, n - counts.iter().rev().scan(0, past).position(|p| p)?])
    };
    let ends = |(cols, rows)| ends(cols).zip(ends(rows)).map(|([left, right], [top, bottom])| [left, right, top, bottom]);
    cols.chunks_exact(n).zip(rows.chunks_exact(n)).map(ends).collect()
}

pub struct Width {
    pub max: f64,
    pub at: (usize, usize),
    /// Middle of the worst band, 0 at the lowest and 1 at the highest row of the reference.
    pub height: f64,
}

/// Largest difference in mean figure width over full bands of `band` rows, counted from the lowest
/// row of the reference. A band counts only if both figures are present in each of its rows.
pub fn width(r: &[Label], m: &[Label], n: usize, band: usize) -> Option<Width> {
    let span = |img: &[Label], y: usize| {
        let row = &img[y * n..(y + 1) * n];
        Some((row.iter().position(|&l| l != 0)?, row.iter().rposition(|&l| l != 0)?))
    };
    let rows: Vec<_> = (0..n).map(|y| span(r, y).zip(span(m, y))).collect();
    let top = (0..n).find(|&y| span(r, y).is_some())?;
    let bottom = (0..n).rfind(|&y| span(r, y).is_some())?;
    let mut best: Option<Width> = None;
    let mut end = bottom + 1;
    while end >= top + band {
        let start = end - band;
        if let Some(rows) = rows[start..end].iter().copied().collect::<Option<Vec<_>>>() {
            // Signed growth of the model beyond the reference on each side, summed over the band.
            let left: i64 = rows.iter().map(|((r, _), (m, _))| *r as i64 - *m as i64).sum();
            let right: i64 = rows.iter().map(|((_, r), (_, m))| *m as i64 - *r as i64).sum();
            let diff = (left + right).abs() as f64 / band as f64;
            if best.as_ref().map_or(true, |b| diff > b.max) {
                let mid = start + band / 2;
                let (lo, hi) = rows[band / 2].0;
                let x = if left.abs() > right.abs() { lo } else { hi };
                let height = ((bottom + 1) as f64 - (start + end) as f64 * 0.5) / (bottom + 1 - top) as f64;
                best = Some(Width { max: diff, at: (x, mid), height });
            }
        }
        end = start;
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distance_transform_matches_brute_force() {
        let (w, h) = (23, 17);
        for seed in 1..40u64 {
            let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let set: Contour = (0..w * h)
                .filter(|_| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    s % 97 < seed % 7 + 1
                })
                .collect();
            if set.is_empty() {
                continue;
            }
            let d = distance2(set.iter().copied(), w, h);
            for i in 0..w * h {
                let d2 = |&j: &usize| {
                    let (dx, dy) = ((i % w) as i64 - (j % w) as i64, (i / w) as i64 - (j / w) as i64);
                    dx * dx + dy * dy
                };
                assert_eq!(d[i], set.iter().map(d2).min().unwrap(), "seed {seed} pixel {i}");
            }
        }
    }
}
