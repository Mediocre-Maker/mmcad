//! Sudden changes of one model while it turns: parts that switch, morphs that jump.
//!
//! Turning a model by one step moves every edge a little. In a small cell of the image the number
//! of changed pixels therefore stays close to that of the steps before and after. A cell in which
//! one step changes far more than its neighbours is a jump.

use crate::config::{Sweep, Views};
use crate::glb::Model;
use crate::raster::{Budget, Camera, Label};
use crate::{draw, fit, pose, pose_visits, round4, visits};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

/// Cells along each side of the image.
const GRID: usize = 32;
/// A jump changes more than this many times what the neighbouring steps change.
const FACTOR: u64 = 3;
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

pub fn run(model: &Model, views: &Views, sweep: &Sweep, budget: &mut Budget) -> Result<Vec<Value>, String> {
    let names: BTreeSet<&str> = model.parts.iter().map(|p| &*p.material).collect();
    let names: Vec<&str> = names.into_iter().collect();
    if names.len() >= Label::MAX as usize {
        return Err("too many materials for a sweep".into());
    }
    let labels: Vec<Label> =
        model.parts.iter().map(|p| names.partition_point(|n| *n < &*p.material) as Label + 1).collect();
    let (center, scale) = fit(model, views, sweep.size);
    let n = sweep.size;
    let yaw = |k: usize| (sweep.from + sweep.step * k as f64).rem_euclid(360.0);
    let camera = |k: usize| Camera::new(yaw(k), sweep.pitch, 0.0, center, scale, n);
    let fragments = |k: usize| pose(model, &labels, views, yaw(k), &[]);

    // Refuse too much work before the first pixel is drawn.
    let cost = |k: usize| visits(&fragments(k), &camera(k));
    let all: Vec<usize> = (0..=sweep.steps).collect();
    let same = pose_visits(model, views) + (n * n) as u64;
    budget.spend(same.saturating_mul(sweep.steps as u64 + 1))?;
    for some in all.chunks(64) {
        for visits in each(some.len(), |_: &mut (), i| cost(some[i]))? {
            budget.spend(visits)?;
        }
    }

    let image = |k: usize| draw(&fragments(k), &camera(k)).map(|canvas| canvas.labels);
    let cell = n.div_ceil(GRID);
    let side = n.div_ceil(cell);
    let cell_of = |i: usize| i / n / cell * side + i % n / cell;

    // Only two images per thread are kept: all of them together could fill the memory.
    let changed = each(sweep.steps, |last: &mut Vec<Label>, k| {
        let before = if last.is_empty() { image(k)? } else { std::mem::take(last) };
        *last = image(k + 1)?;
        let mut count = vec![0u32; side * side];
        for (i, _) in before.iter().zip(last.iter()).enumerate().filter(|(_, (a, b))| a != b) {
            count[cell_of(i)] += 1;
        }
        Ok(count)
    })?;

    let closed = (sweep.step * sweep.steps as f64 - 360.0).abs() < 1e-6;
    let steps = sweep.steps as isize;
    let area = (cell * cell) as f64;
    let least = (sweep.min / 100.0 * area).ceil() as u64;
    let mut jumps = Vec::new();
    for (k, now) in changed.iter().enumerate() {
        let near = (-REACH..=REACH).filter(|&d| d != 0).map(|d| k as isize + d);
        // The last step of a full circle is followed by the first one.
        let near: BTreeSet<isize> = near.map(|j| if closed { j.rem_euclid(steps) } else { j }).collect();
        let near: Vec<usize> = near.into_iter().filter(|j| (0..steps).contains(j)).map(|j| j as usize).filter(|&j| j != k).collect();
        let usual2 = |c: usize| median2(&mut near.iter().map(|&j| changed[j][c]).collect::<Vec<_>>());
        let hits: Vec<(usize, u64)> = (0..side * side)
            .filter(|&c| now[c] as u64 >= least)
            .map(|c| (c, usual2(c)))
            .filter(|&(c, usual2)| 2 * now[c] as u64 > FACTOR * usual2 + 2 * least)
            .collect();
        // The first one of equals, so that the result does not depend on the order of a sort.
        let Some(&(c, usual2)) = hits.iter().rev().max_by_key(|&&(c, usual2)| 2 * now[c] as u64 - usual2) else { continue };
        jumps.push((k, c, usual2, hits.iter().map(|h| h.0).collect::<BTreeSet<_>>()));
    }

    each(jumps.len(), |_: &mut (), j| {
        let (k, c, usual2, inside) = &jumps[j];
        let (k, c) = (*k, *c);
        let mut swaps: BTreeMap<(Label, Label), usize> = BTreeMap::new();
        for (i, (&a, &b)) in image(k)?.iter().zip(&image(k + 1)?).enumerate() {
            if a != b && inside.contains(&cell_of(i)) {
                *swaps.entry((a, b)).or_default() += 1;
            }
        }
        let mut swaps: Vec<_> = swaps.into_iter().collect();
        swaps.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let name = |l: Label| if l == 0 { "(empty)" } else { names[l as usize - 1] };
        let middle = |c: usize| (c * cell + cell / 2).min(n - 1);
        Ok(json!({
            "from": round4(sweep.from + sweep.step * k as f64),
            "to": round4(sweep.from + sweep.step * (k + 1) as f64),
            "px": [middle(c % side), middle(c / side)],
            "changed": round4(changed[k][c] as f64 / area * 100.0),
            "usual": round4(*usual2 as f64 * 0.5 / area * 100.0),
            "cells": inside.len(),
            "materials": swaps.iter().take(3).map(|((a, b), _)| json!([name(*a), name(*b)])).collect::<Vec<_>>(),
        }))
    })
}
