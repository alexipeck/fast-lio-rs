//! `--anchor trial`, run as the program is run, on made-up recordings. For each of its four
//! outcomes: the last word of the pass, and every output file against those of `--anchor always`
//! and `--anchor never`.

use std::collections::BTreeMap;
use std::f64::consts::TAU;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use lio_loop::anchor::{TrunkReturn, create_trunk_points};
use lio_loop::keyframe::{Keyframe, create_keyframes, write_tum};
use lio_loop::math::Pose;

/// Keyframes in a pass, 3 m apart. The second pass runs beside the same trees 100 s later.
const PASS: usize = 21;
/// The program's own choice of the trees it holds out (the table is sorted thickest first).
fn held(tree: usize) -> bool {
    tree % 4 == 3
}

/// A recording of `trees` trunks in two rows, 4 m to the left and right of a straight path, 2.5 m
/// apart: every fourth is held out, so each one held out has a patch of 10 m of its own. On the
/// path as it came, the second pass puts trunk `i` `off(i)` m to the left of where the first does.
/// Written to a folder of its own, which is returned.
fn recording(name: &str, trees: usize, off: impl Fn(usize) -> f64) -> PathBuf {
    shaken(name, trees, off, |_, _| 0.0)
}

/// The same, where keyframe `k` of either pass also puts trunk `i` `along(i, k)` m further along
/// the path.
fn shaken(
    name: &str,
    trees: usize,
    off: impl Fn(usize) -> f64,
    along: impl Fn(usize, usize) -> f64,
) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("trial-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let place = |i: usize| {
        [
            2.5 * (i % 24) as f64,
            if i < 24 { 4.0 } else { -4.0 },
            0.18 - 0.0005 * i as f64,
        ]
    };
    let mut csv = std::fs::File::create(dir.join("trees.csv")).unwrap();
    writeln!(csv, "treeID,X_bh,Y_bh,Z_bh,DBH,note").unwrap();
    for i in 0..trees {
        let [x, y, r] = place(i);
        writeln!(csv, "{},{x},{y},1.3,{},\"\"", 100 + i, 2.0 * r).unwrap();
    }
    let mut keys = create_keyframes(&dir.join("keyframes.bin")).unwrap();
    let mut trunks = create_trunk_points(&dir.join("trunks.bin")).unwrap();
    let mut frames = Vec::new();
    for k in 0..2 * PASS {
        let (pass, step) = (k / PASS, (k % PASS) as f64);
        let pose = Pose {
            t: [3.0 * step, 0.0, 1.5],
            ..Pose::IDENTITY
        };
        let t = 100.0 * pass as f64 + step;
        frames.push((t, pose));
        keys.write(&Keyframe {
            id: k as u32,
            t,
            travel: 3.0 * k as f64,
            pose,
            points: Vec::new(),
        })
        .unwrap();
        let mut returns = Vec::new();
        for i in 0..trees {
            let [x, y, r] = place(i);
            if (x - pose.t[0]).abs() > 6.0 {
                continue;
            }
            // Each keyframe is a few millimetres off by itself, for every trunk alike, in a slow
            // wave along the path.
            let own = 0.006 * (12.9898 * k as f64).sin();
            let c = [
                x + own + along(i, k),
                y + if pass == 1 { off(i) } else { 0.0 },
            ];
            // The face towards the sensor, 150 degrees of it, at two heights in each half metre.
            let to = (pose.t[1] - c[1]).atan2(pose.t[0] - c[0]);
            for height in 0..12 {
                for a in -19..=19 {
                    let a = to + f64::from(a) * TAU / 90.0;
                    returns.push(TrunkReturn::bare(
                        100 + i as u32,
                        [
                            (c[0] + r * a.cos() - pose.t[0]) as f32,
                            (c[1] + r * a.sin() - pose.t[1]) as f32,
                            (0.625 + 0.25 * f64::from(height) - pose.t[2]) as f32,
                        ],
                    ));
                }
            }
        }
        trunks.returns(k as u32, &returns).unwrap();
    }
    keys.finish().unwrap();
    trunks.finish().unwrap();
    write_tum(&dir.join("frames.tum"), &frames).unwrap();
    dir
}

/// One run of the program: every file it wrote, and what it printed.
type Run = (BTreeMap<String, Vec<u8>>, String);

fn run(dir: &Path, anchor: &str, more: &[&str]) -> Run {
    let out = dir.join(format!("out-{anchor}"));
    let _ = std::fs::remove_dir_all(&out);
    let done = Command::new(env!("CARGO_BIN_EXE_lio-loop"))
        .arg(dir)
        .arg(&out)
        .arg("--trees")
        .arg(dir.join("trees.csv"))
        .arg("--trunk-points")
        .arg(dir.join("trunks.bin"))
        .args(["--no-loops", "--anchor", anchor])
        .args(more)
        .output()
        .unwrap();
    let said = String::from_utf8(done.stderr).unwrap();
    assert!(done.status.success(), "{said}");
    let files = std::fs::read_dir(&out)
        .unwrap()
        .map(|f| {
            let f = f.unwrap();
            let name = f.file_name().into_string().unwrap();
            (name, std::fs::read(f.path()).unwrap())
        })
        .collect();
    (files, said)
}

/// The names of the files that are not the same in both, or not in both.
fn differ(a: &Run, b: &Run) -> Vec<String> {
    let mut names: Vec<&String> = a.0.keys().chain(b.0.keys()).collect();
    names.sort();
    names.dedup();
    names
        .into_iter()
        .filter(|n| a.0.get(*n) != b.0.get(*n))
        .cloned()
        .collect()
}

/// The pass's last word.
fn word(r: &Run) -> &str {
    let mut lines = r.1.lines().filter(|l| l.contains("tree-anchor pass:"));
    let last = lines.next_back().unwrap_or_else(|| panic!("{}", r.1));
    last.split(" sightings read").next().unwrap()
}

/// The switches that make files of their own, or solve again after the pass's own solve.
const MORE: &[&str] = &["--scale", "--window", "10", "--window-rounds", "2"];
const SETS: [&[&str]; 2] = [&[], MORE];
/// What the windows print when a tried solve was undone. An undone solve leaves the files of
/// `never` and the same closing line, so this is the one mark it leaves in the printout.
const AGAIN: &str = "at the start, again";

#[test]
fn a_move_the_held_out_trees_gain_by_is_kept_as_always_makes_it() {
    // The whole second pass lies 0.10 m off: the path has drifted. Every keyframe also sees
    // every trunk 0.02 m along the path, one way and the other in turn: the path is rough, and
    // the solve mends that too. (Without this the solve leaves a pass a fraction of a millimetre
    // rougher than it found it, and the trial puts back a move that brings the passes together
    // by 0.10 m: its second condition has no least size.)
    let dir = shaken(
        "kept",
        48,
        |_| 0.10,
        |_, k| {
            if k % 2 == 0 { 0.02 } else { -0.02 }
        },
    );
    for more in SETS {
        let (trial, always) = (run(&dir, "trial", more), run(&dir, "always", more));
        assert!(word(&trial).contains("it moved the path"), "{}", trial.1);
        assert!(
            word(&trial).contains("is not rougher by more than chance"),
            "{}",
            word(&trial)
        );
        assert!(
            word(&trial).contains("Judged by 12 trees seen twice in 12 patches of 10 m"),
            "{}",
            word(&trial)
        );
        assert_eq!(differ(&trial, &always), Vec::<String>::new());
        assert_ne!(trial.0["trajectory.tum"], trial.0["base.tum"]);
        assert_eq!(trial.0.contains_key("scale.tsv"), !more.is_empty());
        // Again: the same.
        let again = run(&dir, "trial", more);
        assert_eq!(differ(&trial, &again), Vec::<String>::new());
        assert_eq!(word(&trial), word(&again));
    }
}

#[test]
fn a_move_they_do_not_gain_by_is_put_back_as_never_leaves_it() {
    // Only the trunks in the solve lie off in the second pass, so the solve moves the path to
    // suit them, and the trunks held out, which agreed, no longer do.
    let dir = recording("back", 48, |i| if held(i) { 0.0 } else { 0.10 });
    for more in SETS {
        let (trial, never) = (run(&dir, "trial", more), run(&dir, "never", more));
        assert!(word(&trial).contains("put the path back"), "{}", trial.1);
        assert!(
            word(&trial).contains("do not agree better"),
            "{}",
            word(&trial)
        );
        assert!(!word(&trial).contains("WARNING"), "{}", word(&trial));
        assert_eq!(differ(&trial, &never), Vec::<String>::new());
        assert_eq!(trial.0["trajectory.tum"], trial.0["base.tum"]);
        // A solve was undone: with windows, they are begun again, and say so.
        assert_eq!(trial.1.contains(AGAIN), more == MORE, "{}", trial.1);
        // There was a move to put back.
        let always = run(&dir, "always", more);
        assert!(differ(&trial, &always).contains(&"trajectory.tum".to_string()));
    }
}

#[test]
fn a_move_that_makes_one_pass_rougher_is_put_back_as_never_leaves_it() {
    // The whole second pass lies 0.10 m off, as in the first test. But the trunks in the solve
    // are also seen 0.03 m along the path one way and the other from keyframe to keyframe, in
    // both passes. The solve shakes the path to suit them. The trunks held out then meet between
    // the passes, and each pass over one of them is rougher than it was.
    let dir = shaken(
        "rougher",
        48,
        |_| 0.10,
        |i, k| match (held(i), k % 2) {
            (true, _) => 0.0,
            (false, 0) => 0.03,
            (false, _) => -0.03,
        },
    );
    for more in SETS {
        let (trial, never) = (run(&dir, "trial", more), run(&dir, "never", more));
        let last = word(&trial);
        assert!(last.contains("put the path back"), "{}", trial.1);
        assert!(
            last.contains("is rougher on the moved path by more than chance and by 1.0 mm or more, though two passes agree better"),
            "{last}"
        );
        assert!(
            last.contains("the interval must reach 0 or the change be under 1.0 mm"),
            "{last}"
        );
        assert!(!last.contains("WARNING"), "{last}");
        assert_eq!(differ(&trial, &never), Vec::<String>::new());
        assert_eq!(trial.0["trajectory.tum"], trial.0["base.tum"]);
        // There was a move to put back.
        let always = run(&dir, "always", more);
        assert!(differ(&trial, &always).contains(&"trajectory.tum".to_string()));
    }
}

#[test]
fn with_too_few_patches_of_trees_held_out_the_path_is_left_with_a_warning() {
    // The path has drifted as in the first test, but the trees held out stand in nine patches.
    let dir = recording("few", 36, |_| 0.10);
    for more in SETS {
        let (trial, never) = (run(&dir, "trial", more), run(&dir, "never", more));
        let last = word(&trial);
        assert!(last.starts_with("WARNING, tree-anchor pass"), "{last}");
        assert!(
            last.contains("Only 9 patches of 10 m hold") && last.contains("10 are needed"),
            "{last}"
        );
        assert_eq!(differ(&trial, &never), Vec::<String>::new());
        // Nothing was solved, so nothing was undone: the windows are not begun again.
        assert!(!trial.1.contains(AGAIN), "{}", trial.1);
    }
}

#[test]
fn a_trial_with_nothing_to_judge_by_is_refused() {
    let dir = recording("refused", 4, |_| 0.0);
    let trees = dir
        .join("trees.csv")
        .into_os_string()
        .into_string()
        .unwrap();
    let trunks = dir
        .join("trunks.bin")
        .into_os_string()
        .into_string()
        .unwrap();
    let with = ["--trees", &trees, "--trunk-points", &trunks, "--hold-out"];
    for more in [
        vec![],
        [&with[..], &["0"]].concat(),
        [&with[..], &["1"]].concat(),
    ] {
        let done = Command::new(env!("CARGO_BIN_EXE_lio-loop"))
            .arg(&dir)
            .arg(dir.join("out"))
            .args(["--no-loops", "--anchor", "trial"])
            .args(more)
            .output()
            .unwrap();
        assert_eq!(done.status.code(), Some(2));
        let said = String::from_utf8(done.stderr).unwrap();
        assert!(
            said.contains("--anchor trial judges by the trees held out"),
            "{said}"
        );
        assert!(!dir.join("out").exists());
    }
    // Nor with --wide: the trial would judge the trees before --wide joins the trunks.
    for wide in ["--wide", "--wide-score"] {
        let done = Command::new(env!("CARGO_BIN_EXE_lio-loop"))
            .arg(&dir)
            .arg(dir.join("out"))
            .args(["--no-loops", "--anchor", "trial"])
            .args([&with[..], &["4", wide]].concat())
            .output()
            .unwrap();
        assert_eq!(done.status.code(), Some(2));
        let said = String::from_utf8(done.stderr).unwrap();
        assert!(
            said.contains("--anchor trial does not go with --wide"),
            "{said}"
        );
        assert!(!dir.join("out").exists());
    }
}

/// Two passes on opposite sides of asymmetric trunks whose estimated path is shrunk in scale by
/// 0.8 %. With `--ray-slope fit` the pass mistakes the path's scale error for a positive range
/// slope, which leaks into the held-out across-ray gap whenever the two passes see a trunk at
/// unequal ranges. By default the slope is held at 0.
#[test]
fn a_contracted_path_does_not_fit_a_spurious_ray_slope() {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("trial-ray-slope");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // Pass 0 along y = 0, pass 1 along y = 6 + 0.14 * x (separation 6..14.4 m, x in 0..60 m).
    // Trunks sit asymmetrically between the two passes (at 25 % and 75 % of the gap) so every
    // pair sees its trunk from opposite sides and at unequal ranges.
    let trees = 48usize;
    let sep = |x: f64| 6.0 + 0.14 * x;
    let place = |i: usize| {
        let x = 2.5 * (i % 24) as f64 + 1.0;
        let frac = if i < 24 { 0.25 } else { 0.75 };
        [x, frac * sep(x), 0.16 - 0.0005 * i as f64]
    };
    // The estimated path is uniformly contracted by 0.8 % relative to truth.
    let s = 0.992f64;
    let mut csv = std::fs::File::create(dir.join("trees.csv")).unwrap();
    writeln!(csv, "treeID,X_bh,Y_bh,Z_bh,DBH,note").unwrap();
    for i in 0..trees {
        let [x, y, r] = place(i);
        writeln!(csv, "{},{},{},1.3,{},\"\"", 100 + i, s * x, s * y, 2.0 * r).unwrap();
    }
    let mut keys = create_keyframes(&dir.join("keyframes.bin")).unwrap();
    let mut trunks = create_trunk_points(&dir.join("trunks.bin")).unwrap();
    let mut frames = Vec::new();
    for k in 0..2 * PASS {
        let (pass, step) = (k / PASS, (k % PASS) as f64);
        let x_tr = 3.0 * step;
        let y_tr = if pass == 0 { 0.0 } else { sep(x_tr) };
        let pose = Pose {
            t: [s * x_tr, s * y_tr, 1.5],
            ..Pose::IDENTITY
        };
        let t = 100.0 * pass as f64 + step;
        frames.push((t, pose));
        keys.write(&Keyframe {
            id: k as u32,
            t,
            travel: 3.0 * k as f64,
            pose,
            points: Vec::new(),
        })
        .unwrap();
        let mut returns = Vec::new();
        for i in 0..trees {
            let [x, y, r] = place(i);
            if (x - x_tr).abs() > 7.0 {
                continue;
            }
            // Exact cylinder returns in the sensor's true frame (no noise, no sensor slope).
            let to = (y_tr - y).atan2(x_tr - x);
            for height in 0..12 {
                for a in -19..=19 {
                    let a = to + f64::from(a) * TAU / 90.0;
                    returns.push(TrunkReturn::bare(
                        100 + i as u32,
                        [
                            (x + r * a.cos() - x_tr) as f32,
                            (y + r * a.sin() - y_tr) as f32,
                            (0.625 + 0.25 * f64::from(height) - 1.5) as f32,
                        ],
                    ));
                }
            }
        }
        trunks.returns(k as u32, &returns).unwrap();
    }
    keys.finish().unwrap();
    trunks.finish().unwrap();
    write_tum(&dir.join("frames.tum"), &frames).unwrap();

    let held = run(&dir, "never", &[]);
    assert!(
        held.1.contains("+0.0000 m per metre of range"),
        "{}",
        held.1
    );
    let fitted = run(&dir, "never", &["--ray-slope", "fit"]);
    let line = fitted
        .1
        .lines()
        .find(|l| l.contains("m per metre of range"))
        .unwrap();
    let slope: f64 = line
        .split(" m ")
        .nth(1)
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!(
        slope > 0.005,
        "expected spurious positive range slope on contracted path, got {slope} ({line})"
    );
}
