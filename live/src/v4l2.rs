//! Minimal V4L2 capture through kernel ioctls (64-bit Linux).

use anyhow::{Result, bail};
use std::fs::{File, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::OpenOptionsExt;

const fn ioc(dir: u32, nr: u32, size: u32) -> libc::c_ulong {
    ((dir << 30) | (size << 16) | ((b'V' as u32) << 8) | nr) as libc::c_ulong
}

const QUERYCAP: libc::c_ulong = ioc(2, 0, 104);
const ENUM_FMT: libc::c_ulong = ioc(3, 2, 64);
const S_FMT: libc::c_ulong = ioc(3, 5, 208);
const REQBUFS: libc::c_ulong = ioc(3, 8, 20);
const QUERYBUF: libc::c_ulong = ioc(3, 9, 88);
const QBUF: libc::c_ulong = ioc(3, 15, 88);
const DQBUF: libc::c_ulong = ioc(3, 17, 88);
const STREAMON: libc::c_ulong = ioc(1, 18, 4);
const STREAMOFF: libc::c_ulong = ioc(1, 19, 4);
const S_PARM: libc::c_ulong = ioc(3, 22, 204);
const ENUM_FRAMESIZES: libc::c_ulong = ioc(3, 74, 44);
const ENUM_FRAMEINTERVALS: libc::c_ulong = ioc(3, 75, 52);

const CAPTURE: u32 = 1;
const MMAP: u32 = 1;

#[repr(C, align(8))]
struct Buf<const N: usize>([u8; N]);

impl<const N: usize> Buf<N> {
    fn new() -> Self {
        Buf([0; N])
    }
    fn u32(&self, o: usize) -> u32 {
        u32::from_ne_bytes(self.0[o..o + 4].try_into().unwrap())
    }
    fn set(&mut self, o: usize, v: u32) {
        self.0[o..o + 4].copy_from_slice(&v.to_ne_bytes());
    }
    fn text(&self, o: usize, n: usize) -> String {
        let s = &self.0[o..o + n];
        let end = s.iter().position(|&b| b == 0).unwrap_or(n);
        String::from_utf8_lossy(&s[..end]).trim().to_string()
    }
}

fn ioctl<const N: usize>(fd: i32, req: libc::c_ulong, b: &mut Buf<N>) -> std::io::Result<()> {
    loop {
        let r = unsafe { libc::ioctl(fd, req as _, b.0.as_mut_ptr()) };
        if r >= 0 {
            return Ok(());
        }
        let e = std::io::Error::last_os_error();
        if e.kind() != std::io::ErrorKind::Interrupted {
            return Err(e);
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Mode {
    pub fourcc: String,
    pub width: u32,
    pub height: u32,
    pub fps: f64,
}

impl Mode {
    pub fn new(f: &str, w: u32, h: u32, fps: f64) -> Self {
        Mode {
            fourcc: f.into(),
            width: w,
            height: h,
            fps,
        }
    }
    pub fn label(&self) -> String {
        let fps = if self.fps.fract() == 0.0 {
            format!("{}", self.fps as u32)
        } else {
            format!("{:.2}", self.fps)
        };
        format!("{} {}x{}@{}", self.fourcc, self.width, self.height, fps)
    }
    pub fn parse(s: &str) -> Result<Mode> {
        let parse = || -> Option<Mode> {
            let mut it = s.split_whitespace();
            let f = it.next()?.to_uppercase();
            let (wh, fps) = it.next()?.split_once('@')?;
            let (w, h) = wh
                .to_lowercase()
                .split_once('x')
                .map(|(a, b)| (a.to_string(), b.to_string()))?;
            Some(Mode {
                fourcc: f,
                width: w.parse().ok()?,
                height: h.parse().ok()?,
                fps: fps.parse().ok()?,
            })
        };
        parse().ok_or_else(|| {
            anyhow::anyhow!("invalid capture mode {s:?}; expected e.g. 'MJPG 1280x720@60'")
        })
    }
}

#[derive(Clone, Debug)]
pub struct Device {
    pub path: String,
    pub name: String,
    pub bus: String,
    pub modes: Vec<Mode>,
    pub warning: Option<String>,
}

pub fn common_modes() -> Vec<Mode> {
    vec![
        Mode::new("MJPG", 1920, 1080, 60.0),
        Mode::new("MJPG", 1280, 720, 60.0),
        Mode::new("MJPG", 1920, 1080, 30.0),
        Mode::new("MJPG", 1280, 720, 30.0),
        Mode::new("YUYV", 1280, 720, 10.0),
        Mode::new("YUYV", 640, 480, 30.0),
    ]
}

pub fn preferred_mode(modes: &[Mode]) -> Mode {
    for (w, h) in [(1280, 720), (1920, 1080)] {
        if let Some(m) = modes.iter().find(|m| {
            m.fourcc == "MJPG" && m.width == w && m.height == h && (m.fps - 60.0).abs() < 1.0
        }) {
            return m.clone();
        }
    }
    modes
        .first()
        .cloned()
        .unwrap_or_else(|| common_modes()[0].clone())
}

fn fourcc_str(v: u32) -> String {
    String::from_utf8_lossy(&v.to_le_bytes()).trim().to_string()
}

fn fourcc_val(s: &str) -> u32 {
    let mut b = [b' '; 4];
    for (d, s) in b.iter_mut().zip(s.bytes()) {
        *d = s;
    }
    u32::from_le_bytes(b)
}

fn open(path: &str) -> std::io::Result<File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(libc::O_NONBLOCK)
        .open(path)
}

fn rates(fd: i32, pf: u32, w: u32, h: u32) -> Vec<f64> {
    let mut out: Vec<f64> = Vec::new();
    for i in 0..256 {
        let mut b = Buf::<52>::new();
        b.set(0, i);
        b.set(4, pf);
        b.set(8, w);
        b.set(12, h);
        if ioctl(fd, ENUM_FRAMEINTERVALS, &mut b).is_err() {
            break;
        }
        let (kind, num, den) = (b.u32(16), b.u32(20), b.u32(24));
        if kind == 1 && num != 0 {
            out.push(((den as f64 / num as f64) * 100.0).round() / 100.0);
        } else {
            let (n2, d2) = (b.u32(28), b.u32(32));
            let fmax = if num != 0 {
                den as f64 / num as f64
            } else {
                60.0
            };
            let fmin = if n2 != 0 { d2 as f64 / n2 as f64 } else { 1.0 };
            out.extend(
                [60.0, 50.0, 30.0, 25.0]
                    .into_iter()
                    .filter(|f| *f >= fmin - 1e-3 && *f <= fmax + 1e-3),
            );
            break;
        }
    }
    out.sort_by(|a, b| b.total_cmp(a));
    out.dedup();
    out
}

fn modes(fd: i32) -> Vec<Mode> {
    let mut out = Vec::new();
    for i in 0..256 {
        let mut b = Buf::<64>::new();
        b.set(0, i);
        b.set(4, CAPTURE);
        if ioctl(fd, ENUM_FMT, &mut b).is_err() {
            break;
        }
        let pf = b.u32(44);
        let fcc = fourcc_str(pf);
        if !supported(&fcc) {
            continue;
        }
        let mut sizes = Vec::new();
        for j in 0..256 {
            let mut s = Buf::<44>::new();
            s.set(0, j);
            s.set(4, pf);
            if ioctl(fd, ENUM_FRAMESIZES, &mut s).is_err() {
                break;
            }
            if s.u32(8) == 1 {
                sizes.push((s.u32(12), s.u32(16)));
            } else {
                let (w0, w1, h0, h1) = (s.u32(12), s.u32(16), s.u32(24), s.u32(28));
                sizes.extend(
                    [(1920, 1080), (1280, 720), (720, 480), (640, 480)]
                        .into_iter()
                        .filter(|&(w, h)| w >= w0 && w <= w1 && h >= h0 && h <= h1),
                );
                break;
            }
        }
        for (w, h) in sizes {
            let mut r = rates(fd, pf, w, h);
            if r.is_empty() {
                r.push(0.0);
            }
            out.extend(r.into_iter().map(|f| Mode::new(&fcc, w, h, f)));
        }
    }
    out.sort_by(|a, b| {
        (a.fourcc != "MJPG")
            .cmp(&(b.fourcc != "MJPG"))
            .then((b.width * b.height).cmp(&(a.width * a.height)))
            .then(b.fps.total_cmp(&a.fps))
    });
    out.dedup();
    out
}

fn supported(fcc: &str) -> bool {
    matches!(fcc, "MJPG" | "JPEG" | "YUYV" | "UYVY")
}

pub fn list_devices() -> Vec<Device> {
    let mut nodes: Vec<(u32, String)> = std::fs::read_dir("/dev")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let n = e.file_name().to_string_lossy().to_string();
            let i = n.strip_prefix("video")?.parse().ok()?;
            Some((i, n))
        })
        .collect();
    nodes.sort();
    let mut out = Vec::new();
    for (_, n) in nodes {
        let path = format!("/dev/{n}");
        let name = std::fs::read_to_string(format!("/sys/class/video4linux/{n}/name"))
            .map(|s| s.trim().to_string())
            .unwrap_or(n);
        let mut d = Device {
            path: path.clone(),
            name,
            bus: String::new(),
            modes: Vec::new(),
            warning: None,
        };
        let probe = open(&path).and_then(|f| {
            let mut b = Buf::<104>::new();
            ioctl(f.as_raw_fd(), QUERYCAP, &mut b)?;
            Ok((f, b))
        });
        match probe {
            Ok((f, b)) => {
                let (caps, dcaps) = (b.u32(84), b.u32(88));
                let c = if caps & 0x8000_0000 != 0 { dcaps } else { caps };
                if c & 1 == 0 {
                    continue;
                }
                let card = b.text(16, 32);
                if !card.is_empty() {
                    d.name = card;
                }
                d.bus = b.text(48, 32);
                d.modes = modes(f.as_raw_fd());
            }
            Err(e) => d.warning = Some(format!("no access ({e}); common modes listed")),
        }
        if d.modes.is_empty() {
            d.modes = common_modes();
            d.warning
                .get_or_insert_with(|| "modes not enumerated; common modes listed".into());
        }
        out.push(d);
    }
    out
}

pub struct Capture {
    file: File,
    buffers: Vec<(*mut libc::c_void, usize)>,
    pub mode: Mode,
    stride: usize,
    streaming: bool,
}

unsafe impl Send for Capture {}

impl Capture {
    pub fn open(path: &str, mode: &Mode) -> Result<Self> {
        let file = open(path).map_err(|e| anyhow::anyhow!("cannot open {path}: {e}"))?;
        let fd = file.as_raw_fd();
        let mut f = Buf::<208>::new();
        f.set(0, CAPTURE);
        f.set(8, mode.width);
        f.set(12, mode.height);
        f.set(16, fourcc_val(&mode.fourcc));
        f.set(20, 1); // V4L2_FIELD_NONE
        ioctl(fd, S_FMT, &mut f)
            .map_err(|e| anyhow::anyhow!("cannot set the capture format on {path}: {e}"))?;
        let mut actual = Mode::new(&fourcc_str(f.u32(16)), f.u32(8), f.u32(12), mode.fps);
        if !supported(&actual.fourcc) {
            bail!("unsupported capture format {}", actual.fourcc);
        }
        let stride = (f.u32(24) as usize).max(actual.width as usize * 2);
        if mode.fps > 0.0 {
            let mut p = Buf::<204>::new();
            p.set(0, CAPTURE);
            p.set(12, 1000);
            p.set(16, (mode.fps * 1000.0).round() as u32);
            if ioctl(fd, S_PARM, &mut p).is_ok() && p.u32(12) != 0 {
                actual.fps = ((p.u32(16) as f64 / p.u32(12) as f64) * 100.0).round() / 100.0;
            }
        }
        let mut cap = Capture {
            file,
            buffers: Vec::new(),
            mode: actual,
            stride,
            streaming: false,
        };
        let mut r = Buf::<20>::new();
        r.set(0, 3);
        r.set(4, CAPTURE);
        r.set(8, MMAP);
        ioctl(fd, REQBUFS, &mut r)
            .map_err(|e| anyhow::anyhow!("cannot allocate capture buffers: {e}"))?;
        for i in 0..r.u32(0) {
            let mut b = Self::buffer(i);
            ioctl(fd, QUERYBUF, &mut b)?;
            let (off, len) = (b.u32(64) as libc::off_t, b.u32(72) as usize);
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    fd,
                    off,
                )
            };
            if ptr == libc::MAP_FAILED {
                bail!("cannot map capture buffer");
            }
            cap.buffers.push((ptr, len));
            ioctl(fd, QBUF, &mut b)?;
        }
        let mut t = Buf::<4>::new();
        t.set(0, CAPTURE);
        ioctl(fd, STREAMON, &mut t).map_err(|e| anyhow::anyhow!("cannot start capture: {e}"))?;
        cap.streaming = true;
        Ok(cap)
    }

    fn buffer(i: u32) -> Buf<88> {
        let mut b = Buf::<88>::new();
        b.set(0, i);
        b.set(4, CAPTURE);
        b.set(60, MMAP);
        b
    }

    /// Wait up to timeout_ms for a frame and decode it into RGB.
    pub fn read(&mut self, timeout_ms: i32) -> Result<Option<Vec<u8>>> {
        let fd = self.file.as_raw_fd();
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        };
        let r = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        if r <= 0 {
            return Ok(None);
        }
        if pfd.revents & libc::POLLERR != 0 {
            bail!("the capture device reported an error");
        }
        let mut b = Self::buffer(0);
        match ioctl(fd, DQBUF, &mut b) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => return Ok(None),
            Err(e) => bail!("capture read failed: {e}"),
        }
        let idx = b.u32(0) as usize;
        let used = b.u32(8) as usize;
        let flags = b.u32(12);
        let (ptr, len) = self.buffers[idx];
        let data = unsafe { std::slice::from_raw_parts(ptr as *const u8, used.min(len)) };
        let frame = if flags & 0x40 != 0 || used == 0 {
            None
        } else {
            decode(&self.mode, self.stride, data)
        };
        let mut q = Self::buffer(idx as u32);
        ioctl(fd, QBUF, &mut q)?;
        Ok(frame)
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        if self.streaming {
            let mut t = Buf::<4>::new();
            t.set(0, CAPTURE);
            let _ = ioctl(self.file.as_raw_fd(), STREAMOFF, &mut t);
        }
        for &(p, l) in &self.buffers {
            unsafe { libc::munmap(p, l) };
        }
    }
}

fn decode(mode: &Mode, stride: usize, data: &[u8]) -> Option<Vec<u8>> {
    let (w, h) = (mode.width as usize, mode.height as usize);
    match mode.fourcc.as_str() {
        "MJPG" | "JPEG" => decode_jpeg(data, w, h),
        "YUYV" => yuv422(data, w, h, stride, false),
        "UYVY" => yuv422(data, w, h, stride, true),
        _ => None,
    }
}

pub fn decode_jpeg(data: &[u8], w: usize, h: usize) -> Option<Vec<u8>> {
    use zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};
    let opts = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut d = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(data), opts);
    d.decode_headers().ok()?;
    let info = d.info()?;
    if info.width as usize != w || info.height as usize != h {
        return None;
    }
    let out = d.decode().ok()?;
    (out.len() == w * h * 3).then_some(out)
}

/// BT.601 limited-range YUV 4:2:2 to RGB, as OpenCV does for V4L2 YUYV.
pub fn yuv422(data: &[u8], w: usize, h: usize, stride: usize, uyvy: bool) -> Option<Vec<u8>> {
    if data.len() < stride * (h - 1) + w * 2 {
        return None;
    }
    let mut out = vec![0u8; w * h * 3];
    for y in 0..h {
        let row = &data[y * stride..y * stride + w * 2];
        let dst = &mut out[y * w * 3..(y + 1) * w * 3];
        for (s, d) in row.chunks_exact(4).zip(dst.chunks_exact_mut(6)) {
            let (y0, u, y1, v) = if uyvy {
                (s[1], s[0], s[3], s[2])
            } else {
                (s[0], s[1], s[2], s[3])
            };
            let (u, v) = (u as i32 - 128, v as i32 - 128);
            for (k, yy) in [y0, y1].into_iter().enumerate() {
                let c = (yy as i32 - 16) * 298;
                d[k * 3] = ((c + 409 * v + 128) >> 8).clamp(0, 255) as u8;
                d[k * 3 + 1] = ((c - 100 * u - 208 * v + 128) >> 8).clamp(0, 255) as u8;
                d[k * 3 + 2] = ((c + 516 * u + 128) >> 8).clamp(0, 255) as u8;
            }
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_roundtrip() {
        let m = Mode::parse("MJPG 1280x720@60").unwrap();
        assert_eq!(m.label(), "MJPG 1280x720@60");
        assert!(Mode::parse("nonsense").is_err());
        assert_eq!(preferred_mode(&common_modes()), m);
    }

    #[test]
    fn yuyv_gray() {
        let out = yuv422(&[126, 128, 126, 128], 2, 1, 4, false).unwrap();
        assert!(out.iter().all(|&v| (v as i32 - 128).abs() <= 1));
    }

    #[test]
    fn ioctl_numbers() {
        assert_eq!(S_FMT, 0xc0d0_5605);
        assert_eq!(DQBUF, 0xc058_5611);
        assert_eq!(S_PARM, 0xc0cc_5616);
    }
}
