//! Sudden changes of one model while it turns: parts that switch, morphs that jump.
//!
//! What switches is drawn twice from the same camera, before and after. Nothing has turned between
//! the two images, so every pixel that differs belongs to the switch. That finds thin parts and
//! parts that switch in every step.
//!
//! Hidden surfaces that come out at once are found by their neighbours instead. Turning a model by
//! one step moves every edge a little. In a small cell of the image the number of changed pixels
//! therefore stays close to that of the steps before and after. A cell in which one step changes
//! far more than its neighbours is a jump.

use crate::config::{Sweep, Views};
use crate::glb::{Model, Part};
use crate::raster::{Budget, Camera, Canvas, Label};
use crate::{draw, fit, pose, pose_visits, round4, visits, weights, Fragment, Hides, Weights};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::{Range, RangeInclusive};

/// Cells along each side of the image.
const GRID: usize = 32;
/// A jump changes more than this many times what the neighbouring steps change.
const FACTOR: u64 = 3;
/// A morph that glides moves at most this many times as far as in the next steps on one side.
const GLIDE: f64 = 1.5;
/// At most this many names of parts or morphs in a jump.
const NAMES: usize = 8;
/// A morph that jumps by less than this part of its range is not worth a word if nothing shows.
const NOTABLE: f64 = 0.1;
/// Steps before and after that say what is usual.
const REACH: isize = 3;
const MAX_THREADS: usize = 8;

/// Run `job` for 0..n on a few threads (on one where there are none, as in WASM) and keep the order.
/// Each thread takes a run of consecutive numbers and has a memory of its own, empty at first.
fn each<M: Default, T: Send>(
    n: usize,
    job: impl Fn(&mut M, usize) -> Result<T, String> + Sync,
) -> Result<Vec<T>, String> {
    let some = |range: Range<usize>| {
        let mut memory = M::default();
        range.map(|i| job(&mut memory, i)).collect()
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(MAX_THREADS).min(n);
    if threads < 2 {
        return some(0..n);
    }
    let chunk = n.div_ceil(threads);
    let parts: Vec<Result<Vec<T>, String>> = std::thread::scope(|s| {
        let some = &some;
        let run = |t: usize| s.spawn(move || some((t * chunk).min(n)..((t + 1) * chunk).min(n)));
        let running: Vec<_> = (0..threads).map(run).collect();
        running.into_iter().map(|t| t.join().expect("a sweep thread panicked")).collect()
    });
    Ok(parts.into_iter().collect::<Result<Vec<_>, _>>()?.into_iter().flatten().collect())
}

/// Twice the median, which is a whole number for an even count too.
fn median2(list: &mut [u32]) -> u64 {
    list.sort_unstable();
    let n = list.len();
    list[(n - 1) / 2] as u64 + list[n / 2] as u64
}

/// The part of a morph's step that is no glide. A glide comes from before or goes on afterwards: it
/// moves at most `GLIDE` times as far as each of the two nearest steps on that side, and in the same
/// direction. So neither the ends of a glide nor its turning point is a jump. The factor is small, as
/// one side is enough: what jumps by half and glides on for three steps moves three times as far.
fn sudden(step: f64, before: [f64; 2], after: [f64; 2]) -> f64 {
    let rest = |near: [f64; 2]| {
        let [a, b] = near.map(|s| (GLIDE * s).clamp(step.min(0.0), step.max(0.0)));
        step - if a.abs() < b.abs() { a } else { b }
    };
    let (a, b) = (rest(before), rest(after));
    if a.abs() < b.abs() { a } else { b }
}

/// The steps at these distances from step `k`, without itself. The last step of a full circle is
/// followed by the first.
fn around(k: usize, distances: RangeInclusive<isize>, steps: usize, closed: bool) -> Vec<usize> {
    let n = steps as isize;
    let near = distances.map(|d| k as isize + d);
    let near: BTreeSet<isize> = near.map(|j| if closed { j.rem_euclid(n) } else { j }).collect();
    near.into_iter().filter(|j| (0..n).contains(j)).map(|j| j as usize).filter(|&j| j != k).collect()
}

/// The image is split into cells of `cell` pixels, `side` of them next to each other.
struct Grid {
    n: usize,
    cell: usize,
    side: usize,
}

impl Grid {
    fn at(&self, i: usize) -> usize {
        i / self.n / self.cell * self.side + i % self.n / self.cell
    }

    /// Changed pixels per cell.
    fn changes(&self, before: &[Label], after: &[Label]) -> Vec<u32> {
        let mut count = vec![0; self.side * self.side];
        for (i, _) in before.iter().zip(after).enumerate().filter(|(_, (a, b))| a != b) {
            count[self.at(i)] += 1;
        }
        count
    }

    /// Changed pixels, without those that an edge explains which has moved by one pixel: the old label
    /// is still next to them afterwards, and the new one was there before.
    fn moved(&self, before: &[Label], after: &[Label]) -> usize {
        let n = self.n;
        let beside = |image: &[Label], i: usize, label: Label| {
            let (x, y) = (i % n, i / n);
            let mut rows = y.saturating_sub(1)..=(y + 1).min(n - 1);
            rows.any(|y| image[y * n + x.saturating_sub(1)..=y * n + (x + 1).min(n - 1)].contains(&label))
        };
        let changed = before.iter().zip(after).enumerate().filter(|(_, (a, b))| a != b);
        changed.filter(|&(i, (&a, &b))| !(beside(after, i, a) && beside(before, i, b))).count()
    }

    /// How often each label takes the place of another one within the given cells.
    fn swaps(&self, before: &[Label], after: &[Label], inside: &BTreeSet<usize>) -> Swaps {
        let mut swaps = Swaps::new();
        for (i, (&a, &b)) in before.iter().zip(after).enumerate() {
            if a != b && inside.contains(&self.at(i)) {
                *swaps.entry((a, b)).or_default() += 1;
            }
        }
        swaps
    }
}

type Swaps = BTreeMap<(Label, Label), usize>;

/// Names of the parts that switch and of the morphs that jump in a step.
#[derive(Default)]
struct Names {
    parts: Vec<String>,
    morphs: Vec<String>,
}

/// What a step changes in a view that does not turn.
struct Switch {
    cell: usize,
    changed: u32,
    cells: usize,
    swaps: Swaps,
    names: Names,
}

pub struct Swept {
    pub jumps: Vec<Value>,
    /// Yaw ranges `[first, last]` in which the model reaches over the border of the image.
    pub clipped: Vec<[f64; 2]>,
    /// Steps in which a part switches or a morph jumps, but too little of it shows in the image.
    pub unseen: Vec<Value>,
}

pub fn run(model: &Model, hides: &Hides, views: &Views, sweep: &Sweep, budget: &mut Budget) -> Result<Swept, String> {
    // A part without a material goes by its mesh or node.
    let name = |p: &Part| [&p.material, &p.mesh, &p.node].into_iter().find(|n| !n.is_empty()).cloned();
    let of_part: Vec<_> = model.parts.iter().map(|p| name(p).unwrap_or_else(|| "(unnamed)".into())).collect();
    let names: BTreeSet<&str> = of_part.iter().map(|n| &**n).collect();
    let names: Vec<&str> = names.into_iter().collect();
    if names.len() >= Label::MAX as usize {
        return Err("too many materials for a sweep".into());
    }
    let labels: Vec<Label> = of_part.iter().map(|m| names.partition_point(|n| *n < &**m) as Label + 1).collect();
    let (center, scale) = fit(model, views, sweep.size);
    let n = sweep.size;
    let steps = sweep.steps;
    let closed = (sweep.step * steps as f64 - 360.0).abs() < 1e-6;
    let turned = |k: usize| sweep.from + sweep.step * k as f64;
    // The yaw of image `k`, for all that depends on it, also before and after the sweep. A rounding
    // error between two ways to get it would hide what switches there. So the last image of a full
    // circle is the first one again.
    let yaw = |k: isize| {
        let k = if closed { k.rem_euclid(steps as isize) } else { k };
        (sweep.from + sweep.step * k as f64).rem_euclid(360.0)
    };
    let camera = |k: usize| Camera::new(yaw(k as isize), sweep.pitch, 0.0, center, scale, n);
    let hidden = |k: usize| hides.at(model, views, yaw(k as isize));
    let weights_at = |k: usize| weights(views, yaw(k as isize), &[]);
    let fragments = |k: usize| pose(model, &labels, &hidden(k), &weights_at(k));

    // The morphs that jump in each step, with the weight that they would have without the jump and
    // the size of the jump as a part of their range. The largest come first.
    let used: BTreeSet<&str> = model.parts.iter().flat_map(|p| &p.morphs).map(|m| &*m.name).collect();
    let mut sprung: Vec<Vec<(&str, f64, f64)>> = vec![Vec::new(); steps];
    for (name, curve) in views.morphs.iter().filter(|(name, _)| used.contains(name.as_str())) {
        let at: Vec<f64> = (0..=steps as isize).map(|k| curve.at(yaw(k))).collect();
        let range = at.iter().copied().fold(f64::MIN, f64::max) - at.iter().copied().fold(f64::MAX, f64::min);
        for (k, sprung) in sprung.iter_mut().enumerate() {
            // The curve is known outside of the sweep as well.
            let near = [-2, -1, 0, 1, 2, 3].map(|d| curve.at(yaw(k as isize + d)));
            let step = |j: usize| near[j + 1] - near[j];
            let by = sudden(step(2), [step(0), step(1)], [step(3), step(4)]);
            if by.abs() > 1e-9 {
                sprung.push((name, at[k + 1] - by, by.abs() / range));
            }
        }
    }
    sprung.iter_mut().for_each(|s| s.sort_by(|a, b| b.2.total_cmp(&a.2)));
    // Step `k` after turning, but with the parts of before the turn, or without the jumps of morphs.
    let still = |k: usize, old_parts: bool, old_shape: bool| {
        let mut weights: Weights = weights_at(k + 1);
        if old_shape {
            weights.extend(sprung[k].iter().map(|&(name, weight, _)| (name, weight)));
        }
        pose(model, &labels, &hidden(if old_parts { k } else { k + 1 }), &weights)
    };
    let extras = |k: usize| -> &[(bool, bool)] {
        match (hidden(k) != hidden(k + 1), !sprung[k].is_empty()) {
            (true, true) => &[(true, false), (false, true), (true, true)],
            (true, false) => &[(true, false)],
            (false, true) => &[(false, true)],
            (false, false) => &[],
        }
    };

    // Refuse too much work before the first pixel is drawn.
    let cost = |k: usize| {
        let mut sum = visits(&fragments(k), &camera(k))?;
        for &(parts, shape) in if k < steps { extras(k) } else { &[] } {
            sum = sum.saturating_add(visits(&still(k, parts, shape), &camera(k + 1))?).saturating_add(4 * (n * n) as u64);
        }
        Ok::<u64, String>(sum)
    };
    let all: Vec<usize> = (0..=steps).collect();
    let same = 8 * pose_visits(model, views) + (n * n) as u64;
    budget.spend(same.saturating_mul(steps as u64 + 1))?;
    for some in all.chunks(64) {
        for visits in each(some.len(), |_: &mut (), i| cost(some[i]))? {
            budget.spend(visits)?;
        }
    }

    let image = |parts: Vec<Fragment>, k: usize| draw(&parts, &camera(k)).map(Canvas::finished);
    let cell = n.div_ceil(GRID);
    let grid = Grid { n, cell, side: n.div_ceil(cell) };
    let area = (cell * cell) as f64;
    let least = (sweep.min / 100.0 * area).ceil() as u64;

    // What shows of the switches and jumps of a step, and the names of those that do not show.
    let switch = |k: usize, after: &Canvas| -> Result<(Option<Switch>, Names), String> {
        let drawn = extras(k).iter().map(|&(parts, shape)| image(still(k, parts, shape), k + 1));
        let drawn = drawn.collect::<Result<Vec<_>, _>>()?;
        let many = |a: &Canvas, b: &Canvas| a.labels.iter().zip(&b.labels).filter(|(a, b)| a != b).count() >= sweep.min_px;
        // A long outline that moves by a fraction of a pixel changes many pixels too.
        let much = |a: &Canvas, b: &Canvas| {
            grid.moved(&a.labels, &b.labels) >= sweep.min_px
                || grid.changes(&a.labels, &b.labels).iter().any(|&c| c as u64 >= least)
        };
        // If both happen at once, one may hide the other: a part that is left out while it shrinks to
        // nothing. So each is looked at with and without the other one.
        let (before, by_parts, by_shape) = match (drawn.as_slice(), sprung[k].is_empty()) {
            ([old], true) => (old, many(old, after), false),
            ([old], false) => (old, false, much(old, after)),
            ([old_parts, old_shape, old], _) => {
                let by_parts = many(old_parts, after) || many(old, old_shape);
                let by_shape = much(old_shape, after) || much(old, old_parts);
                (old, by_parts && many(old, after), by_shape && many(old, after))
            }
            _ => return Ok((None, Names::default())),
        };
        let (old, new) = (hidden(k), hidden(k + 1));
        let node = |p: &Part| if p.node.is_empty() { p.mesh.to_string() } else { p.node.to_string() };
        let parts = |wanted: bool| -> Vec<String> {
            let parts = model.parts.iter().zip(old.iter().zip(&new)).filter(|(_, (a, b))| wanted && a != b);
            parts.map(|(p, _)| node(p)).collect::<BTreeSet<_>>().into_iter().take(NAMES).collect()
        };
        let morphs = |wanted: bool, least: f64| -> Vec<String> {
            let morphs = sprung[k].iter().filter(|(_, _, share)| wanted && *share >= least);
            morphs.take(NAMES).map(|(name, ..)| name.to_string()).collect()
        };
        let unseen = Names { parts: parts(!by_parts), morphs: morphs(!by_shape, NOTABLE) };
        if !by_parts && !by_shape {
            return Ok((None, unseen));
        }
        let count = grid.changes(&before.labels, &after.labels);
        let cells: BTreeSet<usize> = (0..count.len()).filter(|&c| count[c] > 0).collect();
        let cell = cells.iter().copied().rev().max_by_key(|&c| count[c]).unwrap_or(0);
        let seen = Switch {
            cell,
            changed: count[cell],
            cells: cells.len(),
            swaps: grid.swaps(&before.labels, &after.labels, &cells),
            names: Names { parts: parts(by_parts), morphs: morphs(by_shape, 0.0) },
        };
        Ok((Some(seen), unseen))
    };

    // Only a few images per thread are kept: all of them together could fill the memory.
    let drawn = each(steps, |last: &mut Option<Canvas>, k| {
        let before = last.take().map_or_else(|| image(fragments(k), k), Ok)?;
        let after = image(fragments(k + 1), k + 1)?;
        let found = (grid.changes(&before.labels, &after.labels), switch(k, &after)?, [before.clipped, after.clipped]);
        *last = Some(after);
        Ok(found)
    })?;
    let changed: Vec<&Vec<u32>> = drawn.iter().map(|d| &d.0).collect();
    let over = |k: usize| if k < steps { drawn[k].2[0] } else { drawn[k - 1].2[1] };
    let mut clipped: Vec<[f64; 2]> = Vec::new();
    for k in (0..=steps).filter(|&k| over(k)) {
        let yaw = round4(turned(k));
        match clipped.last_mut() {
            Some(range) if k > 0 && over(k - 1) => range[1] = yaw,
            _ => clipped.push([yaw, yaw]),
        }
    }

    let mut jumps = Vec::new();
    for (k, now) in changed.iter().enumerate() {
        let near = around(k, -REACH..=REACH, steps, closed);
        let usual2 = |c: usize| median2(&mut near.iter().map(|&j| changed[j][c]).collect::<Vec<_>>());
        if let Some(switch) = &drawn[k].1.0 {
            jumps.push((k, switch.cell, usual2(switch.cell), BTreeSet::new()));
            continue;
        }
        let hits: Vec<(usize, u64)> = (0..now.len())
            .filter(|&c| now[c] as u64 >= least)
            .map(|c| (c, usual2(c)))
            .filter(|&(c, usual2)| 2 * now[c] as u64 > FACTOR * usual2 + 2 * least)
            .collect();
        // The first one of equals, so that the result does not depend on the order of a sort.
        let Some(&(c, usual2)) = hits.iter().rev().max_by_key(|&&(c, usual2)| 2 * now[c] as u64 - usual2) else { continue };
        jumps.push((k, c, usual2, hits.iter().map(|h| h.0).collect::<BTreeSet<_>>()));
    }

    let jumps = each(jumps.len(), |_: &mut (), j| {
        let (k, c, usual2, inside) = &jumps[j];
        let (k, c) = (*k, *c);
        let turning;
        let (changed, cells, swaps, parts, morphs) = match &drawn[k].1.0 {
            Some(s) => (s.changed, s.cells, &s.swaps, &s.names.parts[..], &s.names.morphs[..]),
            None => {
                let (before, after) = (image(fragments(k), k)?, image(fragments(k + 1), k + 1)?);
                turning = grid.swaps(&before.labels, &after.labels, inside);
                (changed[k][c], inside.len(), &turning, &[][..], &[][..])
            }
        };
        let mut swaps: Vec<_> = swaps.iter().collect();
        swaps.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let name = |l: Label| if l == 0 { "(empty)" } else { names[l as usize - 1] };
        let middle = |c: usize| (c * cell + cell / 2).min(n - 1);
        Ok(json!({
            "from": round4(turned(k)),
            "to": round4(turned(k + 1)),
            "px": [middle(c % grid.side), middle(c / grid.side)],
            "changed": round4(changed as f64 / area * 100.0),
            "usual": round4(*usual2 as f64 * 0.5 / area * 100.0),
            "cells": cells,
            "materials": swaps.iter().take(3).map(|((a, b), _)| json!([name(*a), name(*b)])).collect::<Vec<_>>(),
            "parts": parts,
            "morphs": morphs,
        }))
    })?;
    let unseen = drawn.iter().map(|d| &d.1.1).enumerate().filter(|(_, n)| !n.parts.is_empty() || !n.morphs.is_empty());
    let unseen = unseen.map(|(k, n)| {
        json!({ "from": round4(turned(k)), "to": round4(turned(k + 1)), "parts": n.parts, "morphs": n.morphs })
    });
    Ok(Swept { jumps, clipped, unseen: unseen.collect() })
}
