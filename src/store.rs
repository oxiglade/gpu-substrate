use sha2::{Digest, Sha256};
use std::{
    env,
    fs::{self, DirBuilder, OpenOptions},
    io::{self, Read, Write},
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt},
    path::{Path, PathBuf},
    process,
    sync::atomic::{AtomicU64, Ordering},
    time::SystemTime,
};

const HEADER: usize = 32 + 8 + 32;
const MAX_ENTRY: u64 = 16 << 20;
const MAX_TOTAL: u64 = 256 << 20;

/// Identifies compiled code by everything that went into it, such as the source, the options, the
/// compiler and the device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Key([u8; 32]);

impl Key {
    pub fn new(fields: &[&[u8]]) -> Self {
        let mut hash = Sha256::new();
        for field in fields {
            hash.update((field.len() as u64).to_le_bytes());
            hash.update(field);
        }
        Self(hash.finalize().into())
    }
}

/// Compiled shaders and kernels on disk, one file each. Threads and processes can share it.
#[derive(Debug, Clone)]
pub struct Store {
    dir: PathBuf,
}

impl Store {
    /// Open `name` in the user's cache directory, which is `$XDG_CACHE_HOME` or `~/.cache`.
    pub fn open(name: impl AsRef<Path>) -> io::Result<Self> {
        let absolute = |name| {
            env::var_os(name)
                .map(PathBuf::from)
                .filter(|p| p.is_absolute())
        };
        let cache = absolute("XDG_CACHE_HOME")
            .or_else(|| absolute("HOME").map(|p| p.join(".cache")))
            .ok_or(io::ErrorKind::NotFound)?;
        Self::at(cache.join(name))
    }

    /// Open a directory, creating it if needed. Fails if other users can access it. Once it holds
    /// more than 256 MiB, this deletes the entries that have gone unused the longest.
    pub fn at(dir: impl Into<PathBuf>) -> io::Result<Self> {
        let dir = dir.into();
        DirBuilder::new().recursive(true).mode(0o700).create(&dir)?;
        let info = fs::symlink_metadata(&dir)?;
        if !info.is_dir() || !private(&info) {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        let _ = trim(&dir, MAX_TOTAL);
        Ok(Self { dir })
    }

    pub fn path(&self, key: &Key) -> PathBuf {
        let name: String = key.0.iter().map(|b| format!("{b:02x}")).collect();
        self.dir.join(name)
    }

    /// The saved data, or `None` if it is missing, damaged or could be another user's.
    pub fn read(&self, key: &Key) -> Option<Vec<u8>> {
        let mut file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(self.path(key))
            .ok()?;
        let info = file.metadata().ok()?;
        if !info.is_file() || !private(&info) || info.len() > HEADER as u64 + MAX_ENTRY {
            return None;
        }
        let mut bytes = vec![];
        file.read_to_end(&mut bytes).ok()?;
        let (header, data) = bytes.split_at_checked(HEADER)?;
        if header != self::header(key, data) {
            return None;
        }
        let _ = file.set_modified(SystemTime::now());
        Some(bytes.split_off(HEADER))
    }

    /// Save data of up to 16 MiB, replacing what the key had.
    pub fn write(&self, key: &Key, data: &[u8]) -> io::Result<()> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        if data.len() as u64 > MAX_ENTRY {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let next = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = self.path(key);
        let part = path.with_added_extension(format!("{}-{next}", process::id()));
        // Left by a process that died and had the same ID.
        let _ = fs::remove_file(&part);
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&part)?;
        let result = file
            .write_all(&header(key, data))
            .and_then(|()| file.write_all(data))
            .and_then(|()| fs::rename(&part, path));
        if result.is_err() {
            let _ = fs::remove_file(&part);
        }
        result
    }
}

fn header(key: &Key, data: &[u8]) -> [u8; HEADER] {
    let checksum = Sha256::new().chain_update(key.0).chain_update(data);
    let mut header = [0; HEADER];
    header[..32].copy_from_slice(&key.0);
    header[32..40].copy_from_slice(&(data.len() as u64).to_le_bytes());
    header[40..].copy_from_slice(&checksum.finalize());
    header
}

/// Drivers run this data as code, so only the user may have written it.
fn private(info: &fs::Metadata) -> bool {
    let (real, effective) = unsafe { (libc::getuid(), libc::geteuid()) };
    real == effective && info.uid() == real && info.mode() & 0o077 == 0
}

fn trim(dir: &Path, limit: u64) -> io::Result<()> {
    let mut files = vec![];
    for file in fs::read_dir(dir)?.flatten() {
        // Entries and what an interrupted write left. Anything else isn't the store's.
        if file.file_name().len() < 64 {
            continue;
        }
        if let Ok(info) = file.metadata() {
            files.push((info.modified()?, info.len(), file.path()));
        }
    }
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    files.sort();
    for (_, size, path) in files {
        if total <= limit {
            break;
        }
        // This fails when another process has already deleted it, which makes the same room.
        let _ = fs::remove_file(path);
        total -= size;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::{PermissionsExt, symlink};

    fn store(name: &str) -> Store {
        let dir = env::temp_dir().join(format!("gpu-substrate-{name}-{}", process::id()));
        let _ = fs::remove_dir_all(&dir);
        Store::at(dir).unwrap()
    }

    #[test]
    fn only_returns_what_was_saved() {
        let store = store("damage");
        let key = Key::new(&[b"ab", b"c"]);
        let other = Key::new(&[b"a", b"bc"]);
        store.write(&key, b"first").unwrap();
        assert_eq!(store.read(&key).unwrap(), b"first");
        assert!(store.read(&other).is_none());
        fs::copy(store.path(&key), store.path(&other)).unwrap();
        assert!(store.read(&other).is_none());

        let good = fs::read(store.path(&key)).unwrap();
        for i in 0..good.len() {
            let mut bad = good.clone();
            bad[i] ^= 1;
            fs::write(store.path(&key), bad).unwrap();
            assert!(store.read(&key).is_none(), "byte {i}");
            fs::write(store.path(&key), &good[..i]).unwrap();
            assert!(store.read(&key).is_none(), "length {i}");
        }
        fs::write(store.path(&key), [&*good, b"x"].concat()).unwrap();
        assert!(store.read(&key).is_none());
        store.write(&key, b"second").unwrap();
        assert_eq!(store.read(&key).unwrap(), b"second");
        fs::remove_dir_all(store.dir).unwrap();
    }

    #[test]
    fn rejects_what_others_could_have_written() {
        let store = store("private");
        let key = Key::new(&[b"key"]);
        store.write(&key, b"data").unwrap();
        let open = |mode| fs::Permissions::from_mode(mode);
        fs::set_permissions(store.path(&key), open(0o620)).unwrap();
        assert!(store.read(&key).is_none());
        let elsewhere = store.dir.join("elsewhere");
        fs::rename(store.path(&key), &elsewhere).unwrap();
        fs::set_permissions(&elsewhere, open(0o600)).unwrap();
        symlink(&elsewhere, store.path(&key)).unwrap();
        assert!(store.read(&key).is_none());
        store.write(&key, b"data").unwrap();
        assert_eq!(store.read(&key).unwrap(), b"data");
        fs::set_permissions(&store.dir, open(0o770)).unwrap();
        assert!(Store::at(&store.dir).is_err());
        fs::remove_dir_all(store.dir).unwrap();
    }

    #[test]
    fn trimming_at_once_deletes_no_more() {
        let store = store("race");
        let size = HEADER as u64 + 100;
        for i in 0..400u32 {
            store
                .write(&Key::new(&[&i.to_le_bytes()]), &[0; 100])
                .unwrap();
        }
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| trim(&store.dir, 200 * size).unwrap());
            }
        });
        assert_eq!(fs::read_dir(&store.dir).unwrap().count(), 200);
        fs::remove_dir_all(store.dir).unwrap();
    }

    #[test]
    fn deletes_the_longest_unused_first() {
        let store = store("trim");
        let keys = [b"a", b"b", b"c"].map(|k| Key::new(&[k]));
        for (key, age) in keys.iter().zip([30, 20, 10]) {
            store.write(key, &[0; 100]).unwrap();
            let time = SystemTime::now() - std::time::Duration::from_secs(age);
            let file = fs::File::open(store.path(key)).unwrap();
            file.set_modified(time).unwrap();
        }
        store.read(&keys[0]).unwrap();
        let other = store.dir.join("other");
        fs::write(&other, [0; 100]).unwrap();
        let file = fs::File::open(&other).unwrap();
        file.set_modified(SystemTime::UNIX_EPOCH).unwrap();
        trim(&store.dir, 2 * (HEADER as u64 + 100)).unwrap();
        assert_eq!(keys.map(|k| store.read(&k).is_some()), [true, false, true]);
        assert!(other.exists());
        fs::remove_dir_all(store.dir).unwrap();
    }
}
