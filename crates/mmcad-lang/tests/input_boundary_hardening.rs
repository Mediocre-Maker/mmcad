use mmcad_core::Scene;
use mmcad_lang::{eval_script, parse_variant_spec, Dialect, MAX_SCRIPT_BYTES};

fn assert_has_line_col(err: &str, ctx: &str) {
    assert!(
        err.contains("line ") && err.contains("col "),
        "expected 'line ... col ...' for {ctx}, got: {err}"
    );
}

#[test]
fn test_pipe_non_finite_and_math_errors_report_line_and_col() {
    let cases = [
        "b = box(1e999, 1, 1)",
        "b = box(nan, 1, 1)",
        "b = box(inf, 1, 1)",
        "b = box(-inf, 1, 1)",
        "b = box(Infinity, 1, 1)",
        "b = box(1 / 0, 1, 1)",
        "b = box(10 % 0, 1, 1)",
        "b = box(1e308 * 10, 1, 1)",
        "b = box(1e308 + 1e308, 1, 1)",
        "b = box(sqrt(-1), 1, 1)",
        "b = box(asin(2), 1, 1)",
        "b = box(pow(-1, 0.5), 1, 1)",
        "a = 1\nb = box(a, 1e999, 1)",
    ];
    for src in cases {
        let mut s = Scene::new();
        let err = eval_script(&mut s, Dialect::Pipe, src)
            .expect_err(&format!("expected error for: {src}"));
        assert_has_line_col(&err, src);
    }
}

#[test]
fn test_compact_non_finite_and_math_errors_report_line_and_col() {
    let cases = [
        "box b 1e999 1 1",
        "box b nan 1 1",
        "box b inf 1 1",
        "box b -inf 1 1",
        "box b 1/0 1 1",
        "box b 5%0 1 1",
        "box b 1e308*10 1 1",
        "box b 1 1 1\nmov b 0 0 nan",
    ];
    for src in cases {
        let mut s = Scene::new();
        let err = eval_script(&mut s, Dialect::Compact, src)
            .expect_err(&format!("expected error for: {src}"));
        assert_has_line_col(&err, src);
    }
}

#[test]
fn test_empty_strings_and_invalid_axis_rejected() {
    let pipe_bad = [
        "c = cyl(1, 2, 16, \"\")",
        "c = cyl(1, 2, 16, \"w\")",
        "c = cyl(1, 2, 16, \"xz\")",
        "c = cyl(1, 2, axis=123)",
        "c = cone(1, 0.5, 2, 16, \"w\")",
        "c = cone(1, 0.5, 2, axis=\"\")",
        "p = pipe(2, 1, 3, 16, \"bad\")",
        "b = box(2, 2, 2) | align(\"\", \"min\", 0)",
        "b = box(2, 2, 2) | align(\"q\", \"min\", 0)",
        "b = box(2, 2, 2) | align(\"x\", \"\", 0)",
        "b = box(2, 2, 2) | mirror(\"\")",
        "b = box(2, 2, 2) | mirror(\"xy\")",
        "b = box(2, 2, 2) | radial(4, 2, axis=\"w\")",
        "b = box(2, 2, 2) | deform(\"twist\", \"w\", 30)",
        "b = box(2, 2, 2) | deform(\"curve\", axis=\"bad\", path=[(0,0,0),(0,0,2)])",
        "b = box(2, 2, 2) | deform(\"\", \"x\", 10)",
        "b = box(2, 2, 2) | extrude(\"\", 1)",
        "b = box(2, 2, 2) | mat(\"\", color=(0.5, 0.5, 0.5))",
        "b = box(2, 2, 2) | cut(cyl(0.5, 4), tag=\"\")",
        "b = box(2, 2, 2) | intent(\"\")",
        "b = box(2, 2, 2) | intent(\"press-fit\", with=\"\")",
        "b = load(\"\")",
        "units(\"\")",
        "b = box(2, 2, 2)\nconnected(\"\")",
        "b = box(2, 2, 2)\ngrounded(\"\")",
        "f = waves(axis=\"w\")",
        "b = box(2, 2, 2) | displace(axis=\"w\")",
        "b = box(2, 2, 2) | project_uv(mode=\"\", axis=\"z\")",
        "b = box(2, 2, 2) | project_uv(mode=\"planar\", axis=\"\")",
        "b = box(2, 2, 2) | oct_normals(src=\"\")",
        "b = box(2, 2, 2) | oct_normals(range=\"\")",
        "b = box(2, 2, 2) | shade(\"\")",
        "t = tufts(\"\")",
        "checkpoint(\"\")",
        "rollback(\"\")",
        "del(\"\")",
    ];
    for src in pipe_bad {
        let mut s = Scene::new();
        assert!(
            eval_script(&mut s, Dialect::Pipe, src).is_err(),
            "expected Pipe error for: {src}"
        );
    }

    let compact_bad = [
        "cyl c 1 2 16 ax w",
        "cyl c 1 2 16 ax",
        "cyl c 1 2 16 x ax y",
        "box b 2 2 2\nmir b w",
        "box b 2 2 2\nshl b 0.2 bogus",
    ];
    for src in compact_bad {
        let mut s = Scene::new();
        assert!(
            eval_script(&mut s, Dialect::Compact, src).is_err(),
            "expected Compact error for: {src}"
        );
    }

    // Valid documented behavior remains accepted: wall_around_hole(part, "")
    let mut s = Scene::new();
    s.strict_manifold = true;
    let obs = eval_script(
        &mut s,
        Dialect::Pipe,
        "p = box(20, 10, 4, z0=0) | cut(cyl(2, 12))\nassert wall_around_hole(p, \"\") >= 2.5",
    )
    .unwrap();
    assert!(obs.ok);
}

#[test]
fn test_excess_duplicate_and_conflicting_args_rejected() {
    let pipe_bad = [
        "b = box(1, 2, 3, 4)",
        "b = box(sx=1, width=2)",
        "c = cyl(1, 2, 16, \"x\", axis=\"y\")",
        "b = box(2, 2, 2) | move(1, 2, 3, 4)",
        "b = box(2, 2, 2) | mirror(\"x\", true, 1)",
        "b = box(2, 2, 2) | mirror(\"x\", axis=\"y\")",
        "b = box(2, 2, 2) | bevel(vertical, 0.2, w=0.5)",
        "b = box(2, 2, 2) | bevel(vertical, 0.2, 1, 2)",
        "b = box(2, 2, 2) | pivot(1, 2, 3, x=4)",
        "b = box(2, 2, 2) | pivot(at=(1, 2, 3), x=4)",
        "b = box(2, 2, 2) | deform(\"twist\", \"z\", 30, 99)",
        "b = box(2, 2, 2) | deform(\"curve\", [(0,0,0),(0,0,2)], \"extra\")",
        "b = box(2, 2, 2) | flat(1)",
        "b = box(2, 2, 2) | radial(4, true, union=false)",
        "b = component(box(1,1,1), parts=[box(1,1,1)])",
    ];
    for src in pipe_bad {
        let mut s = Scene::new();
        assert!(
            eval_script(&mut s, Dialect::Pipe, src).is_err(),
            "expected Pipe arg error for: {src}"
        );
    }

    let compact_bad = [
        "box b 2 2 2\nmov b 1 2 3 4",
        "box b 2 2 2\nrot b 1 2 3 4",
        "box b 2 2 2\nz0 b 0 1",
        "box b 2 2 2\nundo extra",
        "box b 2 2 2 z0 0 z0 1",
        "box b 2 2 2 rot 0 0 0 rot 10 0 0",
        "box b 2 2 2 @ 0 0 0 @ 1 0 0",
        "box a 1 1 1\nbox b 1 1 1\nadd a b extra",
    ];
    for src in compact_bad {
        let mut s = Scene::new();
        assert!(
            eval_script(&mut s, Dialect::Compact, src).is_err(),
            "expected Compact arg error for: {src}"
        );
    }
}

#[test]
fn test_oversized_script_and_variant_rejected() {
    let huge = "a".repeat(MAX_SCRIPT_BYTES + 1);
    let mut s = Scene::new();
    let err = eval_script(&mut s, Dialect::Pipe, &huge).unwrap_err();
    assert!(err.contains("exceeds maximum size"), "err={err}");

    let verr = parse_variant_spec(&huge).unwrap_err();
    assert!(verr.contains("exceeds maximum size"), "verr={verr}");
}

#[test]
fn test_p1_5_remaining_pos_kwarg_and_compact_placement_holes_rejected() {
    let pipe_bad = [
        "b = box(2,2,2) | cut(cyl(0.5, 6), (1.5, 0, 0))",
        "b = box(2,2,2) | cut(cyl(0.5, 6), other=sphere(1))",
        "_p = box(2,2,2)\na = _p | inst() | move(1,2,3,999)",
        "_p = box(2,2,2)\na = _p | inst((1,0,0), at=(5,0,0))",
        "_p = box(2,2,2)\na = _p | inst((1,0,0), (0,0,90))",
        "_p = box(2,2,2)\na = _p | inst() | scale()",
        "b = extrude2d([(0,0),(2,0),(2,2),(0,2)], 0, 5, z0=3)",
        "b = box(1,1,1) | mat(\"m\", (0.5,0.5,0.5), 0.9, metallic=0.1)",
        "b = fillet2d([(0,0),(4,0),(4,4),(0,4)], 0.2, r=1.0)",
        "b = strand([(0,0,0),(0,0,1)], width=0.2, w=0.5)",
        "b = strand([(0,0,0),(0,0,1)], band_attr=\"\")",
        "b = box(1,1,1) | vcolor(0.1, 0.2, 0.3, color=(1,0,0))",
        "b = box(1,1,1) | vattr(\"_A\", (1,2,3), val=(4,5,6))",
        "b = box(1,1,1) | socket(\"s\", (1,2,3), at=(4,5,6))",
        "p = box(20,10,4) | cut(cyl(2,12), tag=\"h\")\nassert wall_around_hole(p, \"h\", selector=\"h\") >= 2.0",
    ];
    for src in pipe_bad {
        let mut s = Scene::new();
        assert!(
            eval_script(&mut s, Dialect::Pipe, src).is_err(),
            "expected Pipe error for: {src}"
        );
    }

    let compact_bad = [
        "box b 1 1 1 @ 0 0 0 , 5 0 0",
        "new b box 1 1 1 @ 0 0 0 , 5 0 0",
    ];
    for src in compact_bad {
        let mut s = Scene::new();
        assert!(
            eval_script(&mut s, Dialect::Compact, src).is_err(),
            "expected Compact error for: {src}"
        );
    }
}

#[test]
fn test_p1_6_non_finite_selectors_and_no_strict_transform_overflow() {
    let selector_bad = [
        "b = box(2,2,2) | bevel(\"sharp:-inf\", 0.2)",
        "b = box(2,2,2) | bevel(\"dihedral>nan\", 0.2)",
        "b = box(2,2,2) | extrude(\"z>-inf\", 1.0)",
        "b = box(2,2,2) | extrude(\"x<1e999\", 1.0)",
    ];
    for src in selector_bad {
        let mut s = Scene::new();
        assert!(
            eval_script(&mut s, Dialect::Pipe, src).is_err(),
            "expected selector error for: {src}"
        );
    }

    let mut s_pipe = Scene::new();
    s_pipe.strict_manifold = false;
    assert!(
        eval_script(
            &mut s_pipe,
            Dialect::Pipe,
            "b = box(1,1,1) | move(1e308, 0, 0) | move(1e308, 0, 0)"
        )
        .is_err(),
        "expected Pipe --no-strict move overflow error"
    );

    let mut s_cmp = Scene::new();
    s_cmp.strict_manifold = false;
    assert!(
        eval_script(
            &mut s_cmp,
            Dialect::Compact,
            "box b 1 1 1\nmov b 1e308 0 0\nmov b 1e308 0 0"
        )
        .is_err(),
        "expected Compact --no-strict mov overflow error"
    );

    let mut s_trail = Scene::new();
    let err = eval_script(&mut s_trail, Dialect::Pipe, "b = box(1,1,1) )").unwrap_err();
    assert_has_line_col(&err, "trailing token");
}
