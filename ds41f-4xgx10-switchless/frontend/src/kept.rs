//! The settings chosen on the dashboard, kept in a file beside the session table. Only what was chosen stands in it. The disk
//! tier's size is kept by the engine beside its cache files.

use serde_json::{Map, Value};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// Why a choice was not taken; nothing changed.
#[derive(Debug, PartialEq, Eq)]
pub enum NotKept {
    /// The file could not be written.
    File(String),
    /// It was written, but what should have put it in force said no: the file is as it was.
    NotTaken,
}

pub struct Kept {
    file: Option<PathBuf>,
    /// one change at a time, its file included
    changing: Mutex<()>,
    /// the choices in force, unknown names included; held while they are sent, not while the file is written
    chosen: Mutex<Map<String, Value>>,
}

impl Kept {
    /// The choices `file` holds (None: kept in memory only, until this front-end ends).
    pub fn open(file: Option<PathBuf>) -> Kept {
        let chosen = match file.as_ref().map(std::fs::read) {
            Some(Ok(b)) => serde_json::from_slice::<Map<String, Value>>(&b).unwrap_or_else(|e| {
                eprintln!("settings: {}: {e}: no choice of the dashboard is taken from it", file.as_ref().unwrap().display());
                Map::new()
            }),
            _ => Map::new(),
        };
        Kept { file, changing: Mutex::new(()), chosen: Mutex::new(chosen) }
    }

    /// The settings file of a session table: in its folder, named after it (`front.table`: `front-settings.json`).
    pub fn beside(table: &Path) -> PathBuf {
        let stem = table.file_stem().map_or_else(|| "front".into(), |s| s.to_string_lossy().into_owned());
        table.with_file_name(format!("{stem}-settings.json"))
    }

    pub fn with<R>(&self, f: impl FnOnce(&Map<String, Value>) -> R) -> R {
        f(&self.chosen.lock().unwrap_or_else(|e| e.into_inner()))
    }

    pub fn get(&self, key: &str) -> Option<Value> {
        self.with(|c| c.get(key).cloned())
    }

    /// `set` goes in and `gone` goes out, one change at a time: the file first (written whole beside, then renamed over it), then `take`
    /// puts the change in force. If `take` says no, the file is put back.
    pub fn change(&self, set: &Map<String, Value>, gone: &[&str], take: impl FnOnce() -> bool) -> Result<(), NotKept> {
        let _one = self.changing.lock().unwrap_or_else(|e| e.into_inner());
        let before = self.with(Map::clone);
        let mut next = before.clone();
        gone.iter().for_each(|k| drop(next.remove(*k)));
        next.extend(set.clone());
        let differs = next != before;
        if differs {
            self.write(&next).map_err(NotKept::File)?;
        }
        {
            let mut chosen = self.chosen.lock().unwrap_or_else(|e| e.into_inner());
            if take() {
                *chosen = next;
                return Ok(());
            }
        }
        if differs {
            if let Err(e) = self.write(&before) {
                eprintln!("settings: {e}: the file holds a choice that was not taken");
            }
        }
        Err(NotKept::NotTaken)
    }

    fn write(&self, c: &Map<String, Value>) -> Result<(), String> {
        use std::io::Write;
        let Some(f) = &self.file else { return Ok(()) };
        let tmp = f.with_extension("json.new");
        std::fs::File::create(&tmp)
            .and_then(|mut o| o.write_all(Value::Object(c.clone()).to_string().as_bytes()).and_then(|()| o.sync_all()))
            .map_err(|e| format!("{}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, f).map_err(|e| format!("{}: {e}", f.display()))
    }
}
