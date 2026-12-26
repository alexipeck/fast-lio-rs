//! The `lio` program itself: it stops, with an error that names the flag, when it is not given
//! the firing table. Nothing is read and no socket is opened: the arguments are refused first.

use std::process::Command;

#[test]
fn lio_stops_without_the_firing_table() {
    // A build with a firing table among its built-in options has one whatever the command line.
    if option_env!("LIO_DEFAULT_ARGS").is_some_and(|s| s.contains("--firetimes")) {
        return;
    }
    // The files do not exist and the address is this machine's own, so that even a `lio` that
    // took these arguments could reach nothing.
    let runs: [&[&str]; 2] = [
        &["replay", "no-such.pcap", "--angles", "no-such.csv"],
        &[
            "live",
            "--angles",
            "no-such.csv",
            "--max-seconds",
            "1",
            "--bind",
            "127.0.0.1:0",
        ],
    ];
    for args in runs {
        let out = Command::new(env!("CARGO_BIN_EXE_lio"))
            .args(args)
            .output()
            .unwrap();
        let said = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {said}");
        assert!(said.contains("lio: --firetimes is required"), "{said}");
        // The usage that follows the error gives it as required too.
        assert!(said.contains("--angles <csv> --firetimes <csv>"), "{said}");
        assert!(out.stdout.is_empty());
    }
}
