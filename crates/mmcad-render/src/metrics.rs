//! Distances between two label images. Everything here is in pixels.

use std::collections::BTreeMap;

/// Indices (`y * size + x`) of the pixels that form a contour, in raster order.
pub type Contour = Vec<usize>;

fn neighbours(i: usize, n: usize) -> [Option<usize>; 4] {
    let (x, y) = (i % n, i / n);
    [(x > 0).then(|| i - 1), (x + 1 < n).then(|| i + 1), (y > 0).then(|| i - n), (y + 1 < n).then(|| i + n)]
}

/// Figure pixels that touch an empty pixel. `window` says the image border cuts through the figure
/// on purpose, so the border itself is not a contour.
pub fn outline(labels: &[u8], n: usize, window: bool) -> Contour {
    let open = |q: Option<usize>| q.map_or(!window, |q| labels[q] == 0);
    (0..labels.len()).filter(|&i| labels[i] != 0 && neighbours(i, n).into_iter().any(open)).collect()
}

/// For every two labels that touch, the pixels of the lower label that touch the higher one.
pub fn boundaries(labels: &[u8], n: usize) -> BTreeMap<(u8, u8), Contour> {
    let mut out: BTreeMap<(u8, u8), Contour> = BTreeMap::new();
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

/// Squared distance from every pixel to the nearest pixel of `set` (exact, integer only).
/// Two passes: distance along columns, then the lower envelope of parabolas along rows.
fn distance2(set: &[usize], n: usize) -> Vec<i64> {
    let far = 2 * n as i64;
    let mut col = vec![far; n * n];
    for &i in set {
        col[i] = 0;
    }
    for i in n..n * n {
        col[i] = col[i].min(col[i - n] + 1);
    }
    for i in (0..n * n - n).rev() {
        col[i] = col[i].min(col[i + n] + 1);
    }
    let mut out = vec![0i64; n * n];
    // Envelope as (column of the parabola, first x where it is lowest).
    let mut env: Vec<(i64, i64)> = Vec::with_capacity(n);
    for (g, row) in col.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
        let f = |x: i64, c: i64| (x - c) * (x - c) + g[c as usize] * g[c as usize];
        env.clear();
        for u in 0..n as i64 {
            while env.last().is_some_and(|&(c, from)| f(from, c) > f(from, u)) {
                env.pop();
            }
            match env.last() {
                None => env.push((u, 0)),
                Some(&(c, _)) => {
                    let (gu, gc) = (g[u as usize], g[c as usize]);
                    let from = 1 + (u * u - c * c + gu * gu - gc * gc).div_euclid(2 * (u - c));
                    if from < n as i64 {
                        env.push((u, from));
                    }
                }
            }
        }
        let mut k = env.len();
        for x in (0..n as i64).rev() {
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

/// Symmetric distance between two contours: the mean of both directions, and the larger of both maxima.
pub fn gap(a: &Contour, b: &Contour, n: usize) -> Option<Gap> {
    if a.is_empty() || b.is_empty() {
        return None;
    }
    let one_way = |from: &Contour, to: &Contour| {
        let d2 = distance2(to, n);
        let (mut sum, mut worst, mut at) = (0.0, -1, 0);
        for &i in from {
            sum += (d2[i] as f64).sqrt();
            if d2[i] > worst {
                (worst, at) = (d2[i], i);
            }
        }
        (sum / from.len() as f64, worst, at)
    };
    let (ab, ba) = (one_way(a, b), one_way(b, a));
    let (worst, at) = if ba.1 > ab.1 { (ba.1, ba.2) } else { (ab.1, ab.2) };
    Some(Gap { mean: (ab.0 + ba.0) * 0.5, max: (worst as f64).sqrt(), at })
}

/// Intersection over union and pixel counts `(iou, ref, model)`; `iou` is `None` when both are empty.
pub fn overlap(r: &[u8], m: &[u8], inside: impl Fn(u8) -> bool) -> (Option<f64>, usize, usize) {
    let (mut both, mut nr, mut nm) = (0usize, 0usize, 0usize);
    for (&a, &b) in r.iter().zip(m) {
        let (a, b) = (inside(a), inside(b));
        nr += a as usize;
        nm += b as usize;
        both += (a && b) as usize;
    }
    let union = nr + nm - both;
    ((union > 0).then(|| both as f64 / union as f64), nr, nm)
}

pub struct Width {
    pub max: f64,
    pub at: (usize, usize),
    /// Middle of the worst band, 0 at the lowest and 1 at the highest row of the reference.
    pub height: f64,
}

/// Largest difference in mean figure width over full bands of `band` rows, counted from the lowest
/// row of the reference. A band counts only if both figures are present in each of its rows.
pub fn width(r: &[u8], m: &[u8], n: usize, band: usize) -> Option<Width> {
    let span = |img: &[u8], y: usize| {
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
        let n = 23;
        for seed in 1..40u64 {
            let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let set: Contour = (0..n * n)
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
            let d = distance2(&set, n);
            for i in 0..n * n {
                let d2 = |&j: &usize| {
                    let (dx, dy) = ((i % n) as i64 - (j % n) as i64, (i / n) as i64 - (j / n) as i64);
                    dx * dx + dy * dy
                };
                assert_eq!(d[i], set.iter().map(d2).min().unwrap(), "seed {seed} pixel {i}");
            }
        }
    }
}
