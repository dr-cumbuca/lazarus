//! Shared-memory ring buffers exchanged with the inference worker.
//! The layout mirrors lazarus/live_worker.py.

use anyhow::{Context, Result};
use memmap2::MmapMut;
use std::fs::OpenOptions;
use std::os::unix::fs::OpenOptionsExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

pub const GRID_W: usize = 512;
pub const GRID_H: usize = 240;
const MAGIC: u32 = 0x4C5A_4C56;
const VERSION: u32 = 1;
const HEADER: usize = 4096;
const IN_SLOTS: usize = 4;
const IN_HEAD: usize = 64;
pub const IN_BYTES: usize = GRID_H * GRID_W * 3;
const IN_STRIDE: usize = IN_HEAD + IN_BYTES;
const OUT_SLOTS: usize = 3;
const OUT_HEAD: usize = 256;
pub const GRID_RGBA: usize = GRID_H * GRID_W * 4;
const OUT_STRIDE: usize = OUT_HEAD + 2 * GRID_RGBA;
const IN_BASE: usize = HEADER;
const OUT_BASE: usize = IN_BASE + IN_SLOTS * IN_STRIDE;
pub const TOTAL: usize = OUT_BASE + OUT_SLOTS * OUT_STRIDE;

const OFF_IN_SEQ: usize = 8;
const OFF_IN_DONE: usize = 16;
const OFF_OUT_SEQ: usize = 24;
const OFF_OUT_DONE: usize = 32;
const OFF_BUSY: usize = 40;

pub struct Shm {
    map: MmapMut,
    ptr: *mut u8,
    pub path: PathBuf,
}

// Access is coordinated by the sequence counters of the protocol.
unsafe impl Send for Shm {}
unsafe impl Sync for Shm {}

#[derive(Clone)]
pub struct Output {
    pub seq: u64,
    pub frame_id: u64,
    pub t_cap: u64,
    pub t_done: u64,
    pub generation: u32,
    pub redecoded: bool,
    pub output: usize,
    pub aspect: usize,
    pub filter: usize,
    pub timing: [f32; 4],
    pub input: std::sync::Arc<Vec<u8>>,
    pub native: std::sync::Arc<Vec<u8>>,
}

pub struct InputFrame {
    pub seq: u64,
    pub frame_id: u64,
    pub t_cap: u64,
    pub generation: u32,
    pub pre_ms: f32,
    pub rgb: Vec<u8>,
}

#[derive(Clone, Copy)]
pub struct InputMeta {
    pub frame_id: u64,
    pub t_cap: u64,
    pub generation: u32,
}

pub fn now_ns() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

impl Shm {
    pub fn create() -> Result<Self> {
        let dir = if std::path::Path::new("/dev/shm").is_dir() {
            PathBuf::from("/dev/shm")
        } else {
            std::env::temp_dir()
        };
        for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let name = e.file_name().to_string_lossy().to_string();
            if let Some(pid) = name
                .strip_prefix("lazarus-live-")
                .and_then(|p| p.parse::<u32>().ok())
                && !std::path::Path::new(&format!("/proc/{pid}")).exists()
            {
                let _ = std::fs::remove_file(e.path());
            }
        }
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let path = dir.join(format!("lazarus-live-{}-{n}", std::process::id()));
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&path)
            .with_context(|| format!("cannot create {}", path.display()))?;
        file.set_len(TOTAL as u64)?;
        let mut map = unsafe { MmapMut::map_mut(&file)? };
        let ptr = map.as_mut_ptr();
        let shm = Shm { map, ptr, path };
        shm.write_u32(0, MAGIC);
        shm.write_u32(4, VERSION);
        Ok(shm)
    }

    fn atomic(&self, off: usize) -> &AtomicU64 {
        debug_assert!(off % 8 == 0 && off + 8 <= self.map.len());
        unsafe { &*(self.ptr.add(off) as *const AtomicU64) }
    }
    fn read_u64(&self, off: usize) -> u64 {
        self.atomic(off).load(Ordering::Acquire)
    }
    fn write_u64(&self, off: usize, v: u64) {
        self.atomic(off).store(v, Ordering::Release)
    }
    fn raw_u64(&self, off: usize) -> u64 {
        unsafe { std::ptr::read_unaligned(self.ptr.add(off) as *const u64) }
    }
    fn read_u32(&self, off: usize) -> u32 {
        unsafe { std::ptr::read_unaligned(self.ptr.add(off) as *const u32) }
    }
    fn write_u32(&self, off: usize, v: u32) {
        unsafe { std::ptr::write_unaligned(self.ptr.add(off) as *mut u32, v) }
    }
    fn read_f32(&self, off: usize) -> f32 {
        f32::from_bits(self.read_u32(off))
    }
    fn copy_out(&self, off: usize, len: usize) -> std::sync::Arc<Vec<u8>> {
        std::sync::Arc::new(unsafe { std::slice::from_raw_parts(self.ptr.add(off), len).to_vec() })
    }

    /// Publish a 240x512 RGB frame. Only one producer thread may call this.
    pub fn push_input(&self, rgb: &[u8], frame_id: u64, t_cap: u64, generation: u32, pre_ms: f32) {
        assert_eq!(rgb.len(), IN_BYTES);
        let seq = self.read_u64(OFF_IN_SEQ) + 1;
        let base = IN_BASE + (seq as usize % IN_SLOTS) * IN_STRIDE;
        self.write_u64(base, 0);
        std::sync::atomic::fence(Ordering::SeqCst);
        self.write_u64(base + 8, frame_id);
        self.write_u64(base + 16, t_cap);
        self.write_u32(base + 24, generation);
        self.write_u32(base + 28, pre_ms.to_bits());
        unsafe {
            std::ptr::copy_nonoverlapping(rgb.as_ptr(), self.ptr.add(base + IN_HEAD), IN_BYTES)
        };
        self.write_u64(base, seq);
        self.write_u64(OFF_IN_SEQ, seq);
    }

    /// True when the worker has no frame queued or in progress.
    pub fn worker_idle(&self) -> bool {
        self.read_u64(OFF_IN_DONE) >= self.read_u64(OFF_IN_SEQ) && self.read_u64(OFF_BUSY) == 0
    }

    pub fn take_output(&self, last: u64) -> Option<Output> {
        let seq = self.read_u64(OFF_OUT_SEQ);
        if seq <= last {
            return None;
        }
        let base = OUT_BASE + (seq as usize % OUT_SLOTS) * OUT_STRIDE;
        if self.read_u64(base) != seq {
            return None;
        }
        let p = base + OUT_HEAD;
        let out = Output {
            seq,
            frame_id: self.raw_u64(base + 8),
            t_cap: self.raw_u64(base + 16),
            output: self.read_u32(base + 32) as usize,
            aspect: self.read_u32(base + 36) as usize,
            filter: self.read_u32(base + 40) as usize,
            timing: [
                self.read_f32(base + 44),
                self.read_f32(base + 48),
                self.read_f32(base + 52),
                self.read_f32(base + 56),
            ],
            t_done: self.raw_u64(base + 60),
            generation: self.read_u32(base + 68),
            redecoded: self.read_u32(base + 72) != 0,
            input: self.copy_out(p, GRID_RGBA),
            native: self.copy_out(p + GRID_RGBA, GRID_RGBA),
        };
        std::sync::atomic::fence(Ordering::SeqCst);
        if self.read_u64(base) != seq {
            return None;
        }
        self.write_u64(OFF_OUT_DONE, seq);
        Some(out)
    }

    /// Worker side: newest input frame after sequence last.
    pub fn take_input(&self, last: u64) -> Option<InputFrame> {
        let seq = self.read_u64(OFF_IN_SEQ);
        if seq <= last {
            return None;
        }
        let base = IN_BASE + (seq as usize % IN_SLOTS) * IN_STRIDE;
        if self.read_u64(base) != seq {
            return None;
        }
        let f = InputFrame {
            seq,
            frame_id: self.raw_u64(base + 8),
            t_cap: self.raw_u64(base + 16),
            generation: self.read_u32(base + 24),
            pre_ms: self.read_f32(base + 28),
            rgb: unsafe {
                std::slice::from_raw_parts(self.ptr.add(base + IN_HEAD), IN_BYTES).to_vec()
            },
        };
        std::sync::atomic::fence(Ordering::SeqCst);
        if self.read_u64(base) != seq {
            return None;
        }
        self.write_u64(OFF_BUSY, 1);
        self.write_u64(OFF_IN_DONE, seq);
        Some(f)
    }

    pub fn output_seq(&self) -> u64 {
        self.read_u64(OFF_OUT_SEQ)
    }

    pub fn input_seq(&self) -> u64 {
        self.read_u64(OFF_IN_SEQ)
    }

    pub fn set_busy(&self, on: bool) {
        self.write_u64(OFF_BUSY, on as u64);
    }

    /// Worker side: publish a restored frame. Only one worker may call this.
    pub fn publish(
        &self,
        m: &InputMeta,
        input: &[u8],
        out: &[u8],
        timing: [f32; 4],
        scaling: [usize; 3],
        redecoded: bool,
    ) {
        let seq = self.read_u64(OFF_OUT_SEQ) + 1;
        let base = OUT_BASE + (seq as usize % OUT_SLOTS) * OUT_STRIDE;
        self.write_u64(base, 0);
        std::sync::atomic::fence(Ordering::SeqCst);
        let p = base + OUT_HEAD;
        for (k, src) in [input, out].into_iter().enumerate() {
            let dst = unsafe {
                std::slice::from_raw_parts_mut(self.ptr.add(p + k * GRID_RGBA), GRID_RGBA)
            };
            for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(3)) {
                d.copy_from_slice(&[s[0], s[1], s[2], 255]);
            }
        }
        let w64 = |off: usize, v: u64| unsafe {
            std::ptr::write_unaligned(self.ptr.add(base + off) as *mut u64, v)
        };
        w64(8, m.frame_id);
        w64(16, m.t_cap);
        self.write_u32(base + 24, GRID_W as u32);
        self.write_u32(base + 28, GRID_H as u32);
        for (k, v) in scaling.iter().enumerate() {
            self.write_u32(base + 32 + 4 * k, *v as u32);
        }
        for (k, v) in timing.iter().enumerate() {
            self.write_u32(base + 44 + 4 * k, v.to_bits());
        }
        w64(60, now_ns());
        self.write_u32(base + 68, m.generation);
        self.write_u32(base + 72, redecoded as u32);
        self.write_u64(base, seq);
        self.write_u64(OFF_OUT_SEQ, seq);
    }

    #[cfg(test)]
    pub fn consume_input_for_test(&self) -> Option<u64> {
        let seq = self.read_u64(OFF_IN_SEQ);
        if seq <= self.read_u64(OFF_IN_DONE) {
            return None;
        }
        let base = IN_BASE + (seq as usize % IN_SLOTS) * IN_STRIDE;
        let id = self.raw_u64(base + 8);
        self.write_u64(OFF_IN_DONE, seq);
        Some(id)
    }

    pub fn unlink(&self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

impl Drop for Shm {
    fn drop(&mut self) {
        self.unlink();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_round_trip() {
        let s = Shm::create().unwrap();
        let rgb = vec![7u8; IN_BYTES];
        s.push_input(&rgb, 42, 1000, 3, 1.5);
        let f = s.take_input(0).unwrap();
        assert_eq!(
            (f.frame_id, f.t_cap, f.generation, f.pre_ms),
            (42, 1000, 3, 1.5)
        );
        assert_eq!(f.rgb, rgb);
        assert!(!s.worker_idle());
        let m = InputMeta {
            frame_id: f.frame_id,
            t_cap: f.t_cap,
            generation: f.generation,
        };
        s.publish(
            &m,
            &f.rgb,
            &vec![9u8; IN_BYTES],
            [1.0, 2.0, 3.0, 4.0],
            [2, 1, 0],
            false,
        );
        s.set_busy(false);
        assert!(s.worker_idle());
        let o = s.take_output(0).unwrap();
        assert_eq!(
            (o.frame_id, o.generation, o.output, o.aspect, o.filter),
            (42, 3, 2, 1, 0)
        );
        assert_eq!(o.timing, [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(&o.input[..4], &[7, 7, 7, 255]);
        assert_eq!(&o.native[..4], &[9, 9, 9, 255]);
    }
}
