//! imu-check: how well a keyframe dump's IMU (`imu.bin`) agrees with a path.
//!
//! `imu-check DUMP PATH.tum [--bias-fixed GX,GY,GZ,AX,AY,AZ] [--walk] [--g 9.81]
//! [--gyro-noise 0.003] [--acc-noise 0.03] [--shift S]` puts DUMP's keyframes on PATH (interpolated at each
//! keyframe's time), fits the velocities, gravity's direction and the bias (or holds the bias
//! given) with the poses held, and reports the bias, the tilt and each step's misfit. On the
//! sim's truth with the injected bias held, the misfit is the noise alone: a check of frames,
//! clocks and integration. --shift adds S seconds to the path's times (a clock offset test).

use std::path::PathBuf;

use lio_loop::imu::{BiasMode, ImuChain, ImuConfig, read_imu};
use lio_loop::keyframe::{read_keyframes, read_tum};
use lio_loop::math::Pose;

fn main() {
    if let Err(e) = run() {
        eprintln!("imu-check: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut cfg = ImuConfig::default();
    let mut shift = 0.0;
    let mut pos = Vec::new();
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        let mut val = || {
            it.next()
                .ok_or(format!("{a} needs a value"))
                .and_then(|v| v.parse::<f64>().map_err(|e| format!("{a}: {e}")))
        };
        match a.as_str() {
            "--bias-fixed" => {
                let v: Vec<f64> = it
                    .next()
                    .ok_or("--bias-fixed needs a value")?
                    .split(',')
                    .map(|x| x.parse::<f64>().map_err(|e| e.to_string()))
                    .collect::<Result<_, _>>()?;
                cfg.bias = BiasMode::Fixed(<[f64; 6]>::try_from(v).map_err(|_| "six numbers")?);
            }
            "--walk" => cfg.bias = BiasMode::Walk,
            "--shift" => shift = val()?,
            "--g" => cfg.g = val()?,
            "--gyro-noise" => cfg.gyro_noise = val()?,
            "--acc-noise" => cfg.acc_noise = val()?,
            _ => pos.push(a),
        }
    }
    let [dump, path] = <[String; 2]>::try_from(pos).map_err(|_| "need DUMP and PATH.tum")?;
    let dump = PathBuf::from(dump);
    let kfs = read_keyframes(&dump.join("keyframes.bin")).map_err(|e| e.to_string())?;
    let data = read_imu(&dump.join("imu.bin"), cfg.g).map_err(|e| e.to_string())?;
    let mut path = read_tum(std::path::Path::new(&path)).map_err(|e| e.to_string())?;
    for p in &mut path {
        p.0 += shift;
    }
    let at = |t: f64| -> Option<Pose> {
        let i = path.partition_point(|p| p.0 < t);
        if i == 0 || i >= path.len() {
            return None;
        }
        let (a, b) = (&path[i - 1], &path[i]);
        Some(a.1.blend(&b.1, (t - a.0) / (b.0 - a.0)))
    };
    let kept: Vec<(f64, Pose)> = kfs
        .iter()
        .filter_map(|k| at(k.t).map(|p| (k.t, p)))
        .collect();
    let times: Vec<f64> = kept.iter().map(|k| k.0).collect();
    let x: Vec<Pose> = kept.iter().map(|k| k.1).collect();
    let n = data.samples.len();
    eprintln!(
        "{} keyframes on the path of {} poses; {} IMU samples, accelerometer unit {}",
        x.len(),
        path.len(),
        n,
        data.acc_unit
    );
    let chain: &'static ImuChain = Box::leak(Box::new(ImuChain::new(cfg, data, times, &path)));
    let m = chain.prefit(&x, 50);
    let s = chain.state();
    let b = &s.b[0];
    println!(
        "bias gyro {:+.5} {:+.5} {:+.5} rad/s, accelerometer {:+.4} {:+.4} {:+.4} m/s^2; gravity tilt {:+.4} {:+.4} deg",
        b[0],
        b[1],
        b[2],
        b[3],
        b[4],
        b[5],
        s.tilt[0].to_degrees(),
        s.tilt[1].to_degrees()
    );
    let q = |f: fn(&(f64, f64, f64, f64)) -> f64| {
        let mut v: Vec<f64> = m.iter().map(f).collect();
        v.sort_by(f64::total_cmp);
        let rms = (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt();
        (v[v.len() / 2], v[(v.len() * 9) / 10], rms)
    };
    let (r, v, p, c) = (
        q(|m| m.0.to_degrees()),
        q(|m| 1e3 * m.1),
        q(|m| 1e3 * m.2),
        q(|m| m.3 / 9.0),
    );
    println!(
        "misfit a step (median, 90 %, RMS): rotation {:.4} {:.4} {:.4} deg; velocity {:.2} {:.2} {:.2} mm/s; position {:.2} {:.2} {:.2} mm; chi2 per term {:.2} {:.2} {:.2}",
        r.0, r.1, r.2, v.0, v.1, v.2, p.0, p.1, p.2, c.0, c.1, c.2
    );
    // The worst steps, to see where a misfit comes from.
    let mut worst: Vec<usize> = (0..m.len()).collect();
    worst.sort_by(|a, b| m[*b].3.total_cmp(&m[*a].3));
    for &k in worst.iter().take(5) {
        println!(
            "  step {k} at {:.2} s ({:.2} s long): rotation {:.4} deg, velocity {:.2} mm/s, position {:.2} mm, chi2 {:.1}",
            kept[k].0 - kept[0].0,
            kept[k + 1].0 - kept[k].0,
            m[k].0.to_degrees(),
            1e3 * m[k].1,
            1e3 * m[k].2,
            m[k].3
        );
    }
    Ok(())
}
