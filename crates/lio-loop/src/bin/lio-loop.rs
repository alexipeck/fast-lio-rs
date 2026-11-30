//! lio-loop: corrects a FAST-LIO path by redetecting places.
//!
//! Reads a run's keyframes (`keyframes.bin`) and its path at every frame (`frames.tum`) from
//! DUMP, looks for each keyframe in the older map near where the odometry puts it, and solves
//! a pose graph. Writes to OUT: `loops.tsv` (every search and what became of it),
//! `keyframes.tum` (the keyframes after the solve) and `trajectory.tum` (the path at every
//! frame after the solve).

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use lio_loop::keyframe::{read_keyframes, read_tum, write_tum};
use lio_loop::math::{Pose, mul, sub, transpose};
use lio_loop::{LoopConfig, Verdict, candidates, graph, run_jobs, solve};

const USAGE: &str = "lio-loop DUMP OUT [--withhold T0:T1]... [--no-loops] [--threads N]
      [--min-inliers 800] [--min-agree 0.8] [--min-hold 0.03] [--max-rms 0.05] [--passes 2] [--min-travel 15]
DUMP holds keyframes.bin and frames.tum (lio-sch16t --keyframes). --withhold leaves out every
redetection with either keyframe between T0 and T1 (s from the first frame), to score a place
without its own loops. --no-loops solves with the odometry alone.";

struct Args {
    dump: PathBuf,
    out: PathBuf,
    withhold: Vec<(f64, f64)>,
    no_loops: bool,
    cfg: LoopConfig,
}

fn parse_args() -> Result<Args, String> {
    let mut cfg = LoopConfig::default();
    let mut withhold = Vec::new();
    let mut no_loops = false;
    let mut positional = Vec::new();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = || it.next().ok_or(format!("{arg} needs a value"));
        let number = |v: String| {
            v.parse::<f64>()
                .map_err(|_| format!("{arg}: not a number: {v}"))
        };
        match arg.as_str() {
            "--withhold" => {
                let v = value()?;
                let (a, b) = v
                    .split_once(':')
                    .ok_or("--withhold takes T0:T1".to_string())?;
                withhold.push((number(a.into())?, number(b.into())?));
            }
            "--no-loops" => no_loops = true,
            "--threads" => cfg.threads = number(value()?)? as usize,
            "--min-inliers" => cfg.min_inliers = number(value()?)? as usize,
            "--min-agree" => cfg.min_agree = number(value()?)?,
            "--min-hold" => cfg.min_hold = number(value()?)?,
            "--max-rms" => cfg.max_rms = number(value()?)?,
            "--passes" => cfg.passes = number(value()?)? as usize,
            "--min-travel" => cfg.min_travel = number(value()?)?,
            "-h" | "--help" => return Err(String::new()),
            s if s.starts_with("--") => return Err(format!("unknown option {s}")),
            _ => positional.push(arg),
        }
    }
    let [dump, out] =
        <[String; 2]>::try_from(positional).map_err(|_| "need DUMP and OUT".to_string())?;
    Ok(Args {
        dump: dump.into(),
        out: out.into(),
        withhold,
        no_loops,
        cfg,
    })
}

/// (distance across, up, turn in degrees) of `b` against `a`.
fn against(a: &Pose, b: &Pose) -> (f64, f64, f64) {
    let d = sub(b.t, a.t);
    let turn = Pose {
        r: mul(&transpose(&a.r), &b.r),
        t: [0.0; 3],
    }
    .angle();
    ((d[0] * d[0] + d[1] * d[1]).sqrt(), d[2], turn.to_degrees())
}

fn run(a: &Args) -> Result<(), String> {
    let io = |e: std::io::Error| e.to_string();
    let started = Instant::now();
    let kfs = Arc::new(read_keyframes(&a.dump.join("keyframes.bin")).map_err(io)?);
    let frames = read_tum(&a.dump.join("frames.tum")).map_err(io)?;
    if kfs.len() < 2 || frames.is_empty() {
        return Err("too few keyframes or frames".into());
    }
    let t0 = frames[0].0;
    let points: usize = kfs.iter().map(|k| k.points.len()).sum();
    eprintln!(
        "{} keyframes over {:.1} s and {:.1} m, {:.0} points each; {} frames",
        kfs.len(),
        kfs.last().unwrap().t - kfs[0].t,
        kfs.last().unwrap().travel,
        points as f64 / kfs.len() as f64,
        frames.len()
    );

    let jobs = if a.no_loops {
        Vec::new()
    } else {
        candidates(&kfs, &a.cfg)
    };
    let searched = Instant::now();
    let matches = run_jobs(Arc::clone(&kfs), &jobs, &a.cfg)?;
    let search_s = searched.elapsed().as_secs_f64();
    let inside = |t: f64| {
        a.withhold
            .iter()
            .any(|&(lo, hi)| t - t0 >= lo && t - t0 <= hi)
    };
    let solved = Instant::now();
    let sol = solve(
        &kfs,
        &matches,
        &|m| inside(kfs[m.i].t) || inside(kfs[m.j].t),
        &a.cfg,
    );
    let solve_s = solved.elapsed().as_secs_f64();

    std::fs::create_dir_all(&a.out).map_err(io)?;
    let mut w =
        std::io::BufWriter::new(std::fs::File::create(a.out.join("loops.tsv")).map_err(io)?);
    writeln!(
        w,
        "i\tj\tt_i\tt_j\ttravel_between\twindow_xy\tcoarse\tshare\tmatched\tinliers\trms\thold\tshift_x\tshift_y\tshift_z\tturn_deg\tverdict"
    )
    .map_err(io)?;
    let mut count = [0usize; 5];
    for (m, v) in matches.iter().zip(&sol.verdicts) {
        count[*v as usize] += 1;
        let p = kfs[m.i].pose.t;
        let s = sub(m.fix.apply(p), p);
        let job = jobs.iter().find(|j| j.i == m.i && j.j == m.j).unwrap();
        writeln!(
            w,
            "{}\t{}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.3}\t{:.3}\t{}\t{}\t{:.4}\t{:.3}\t{:+.3}\t{:+.3}\t{:+.3}\t{:.2}\t{:?}",
            m.i,
            m.j,
            kfs[m.i].t - t0,
            kfs[m.j].t - t0,
            kfs[m.i].travel - kfs[m.j].travel,
            job.window.xy,
            m.coarse,
            m.share,
            m.matched,
            m.inliers,
            m.rms,
            m.hold,
            s[0],
            s[1],
            s[2],
            m.fix.angle().to_degrees(),
            v
        )
        .map_err(io)?;
    }
    w.flush().map_err(io)?;

    let new_kfs: Vec<(f64, Pose)> = kfs.iter().zip(&sol.poses).map(|(k, p)| (k.t, *p)).collect();
    write_tum(&a.out.join("keyframes.tum"), &new_kfs).map_err(io)?;
    // Every frame, carried by the keyframes either side of it.
    let mut out = Vec::with_capacity(frames.len());
    let mut k = 0;
    for (t, f) in &frames {
        while k + 1 < kfs.len() && kfs[k + 1].t <= *t {
            k += 1;
        }
        let n = (k + 1).min(kfs.len() - 1);
        let u = if n == k || *t <= kfs[k].t {
            0.0
        } else {
            ((t - kfs[k].t) / (kfs[n].t - kfs[k].t)).clamp(0.0, 1.0)
        };
        out.push((
            *t,
            graph::carry(
                f,
                &kfs[k].pose,
                &sol.poses[k],
                &kfs[n].pose,
                &sol.poses[n],
                u,
            ),
        ));
    }
    write_tum(&a.out.join("trajectory.tum"), &out).map_err(io)?;

    let moved = kfs
        .iter()
        .zip(&sol.poses)
        .map(|(k, p)| graph::apart(&k.pose, p))
        .fold(0.0f64, f64::max);
    eprintln!(
        "{} searches in {:.1} s: {} kept, {} poor fits, {} unconfirmed, {} withheld, {} dropped after the first solve; solve {:.1} s",
        matches.len(),
        search_s,
        count[Verdict::Kept as usize],
        count[Verdict::PoorFit as usize],
        count[Verdict::Alone as usize],
        count[Verdict::Withheld as usize],
        count[Verdict::Outlier as usize],
        solve_s
    );
    let (before, after) = (
        against(&frames[0].1, &frames.last().unwrap().1),
        against(&out[0].1, &out.last().unwrap().1),
    );
    eprintln!(
        "last against first: odometry {:.2} m across, {:+.2} m up, turned {:.1} deg; after {:.2} m, {:+.2} m, {:.1} deg; \
         a keyframe moved at most {:.2} m; {:.1} s in all",
        before.0,
        before.1,
        before.2,
        after.0,
        after.1,
        after.2,
        moved,
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

fn main() {
    let a = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            if !e.is_empty() {
                eprintln!("lio-loop: {e}");
            }
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    };
    if let Err(e) = run(&a) {
        eprintln!("lio-loop: {e}");
        std::process::exit(1);
    }
}
