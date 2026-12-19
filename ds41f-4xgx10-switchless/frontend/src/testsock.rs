//! The tests' socket paths: every one inside a folder of this test process's own, removed when the process exits, so that no
//! test leaves a socket in the temporary directory.
use std::path::PathBuf;
use std::sync::OnceLock;

static DIR: OnceLock<PathBuf> = OnceLock::new();

extern "C" {
    fn atexit(f: extern "C" fn()) -> i32;
}

extern "C" fn remove_dir() {
    if let Some(d) = DIR.get() {
        let _ = std::fs::remove_dir_all(d);
    }
}

/// The folder of this process's test sockets: made at the first call, removed at the process's exit.
pub fn dir() -> &'static PathBuf {
    DIR.get_or_init(|| {
        let d = std::env::temp_dir().join(format!("dsfront-tests-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        // SAFETY: atexit takes a plain function pointer; remove_dir only reads the OnceLock and removes a folder
        unsafe { atexit(remove_dir) };
        d
    })
}

/// A socket path for one test; `name` is that test's own, so two tests never share a socket.
pub fn sock(name: &str) -> PathBuf {
    dir().join(format!("{name}.sock"))
}

#[cfg(test)]
mod tests {
    /// No test makes a socket straight in the temporary directory: every one goes through `sock`.
    #[test]
    fn every_test_socket_lives_in_the_process_folder() {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut bad = Vec::new();
        for e in std::fs::read_dir(&src).unwrap() {
            let p = e.unwrap().path();
            if p.extension().map_or(true, |x| x != "rs") || p.ends_with("testsock.rs") {
                continue;
            }
            let s = std::fs::read_to_string(&p).unwrap();
            for (i, l) in s.lines().enumerate() {
                if l.contains("temp_dir().join(") && l.contains(".sock") {
                    bad.push(format!("{}:{}", p.file_name().unwrap().to_string_lossy(), i + 1));
                }
            }
        }
        assert!(bad.is_empty(), "sockets made straight in the temporary directory: {bad:?}");
    }

    /// A path from `sock` lies in the process's folder, which exists.
    #[test]
    fn a_test_socket_is_in_the_process_folder() {
        let p = super::sock("probe");
        assert!(p.starts_with(super::dir()) && super::dir().is_dir(), "{}", p.display());
    }
}
