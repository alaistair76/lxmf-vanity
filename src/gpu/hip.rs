//! HIP backend for AMD GPUs.
use super::{Backend, LaunchArgs};
use std::ffi::{CStr, c_char, c_int, c_void};
unsafe extern "C" {
    fn lxmf_hip_open() -> *mut c_void;
    fn lxmf_hip_close(h: *mut c_void);
    fn lxmf_hip_threads(h: *mut c_void) -> u32;
    fn lxmf_hip_name(h: *mut c_void) -> *const c_char;
    fn lxmf_hip_error() -> *const c_char;
    fn lxmf_hip_init(h: *mut c_void, keys: *const u32) -> c_int;
    fn lxmf_hip_launch(
        h: *mut c_void,
        iters: u32,
        ed: *const u32,
        nh: *const u32,
        want: *const u32,
        mask: *const u32,
        q: *const u32,
        max_hits: u32,
        dump_threads: u32,
        count: *mut u32,
        hits: *mut u64,
        dump: *mut u32,
    ) -> c_int;
}
fn error() -> String {
    unsafe {
        CStr::from_ptr(lxmf_hip_error())
            .to_string_lossy()
            .into_owned()
    }
}
pub struct Hip {
    handle: *mut c_void,
    threads: u32,
    name: String,
}
unsafe impl Send for Hip {}
impl Drop for Hip {
    fn drop(&mut self) {
        unsafe { lxmf_hip_close(self.handle) }
    }
}
impl Hip {
    pub fn new() -> Result<Self, String> {
        let handle = unsafe { lxmf_hip_open() };
        if handle.is_null() {
            return Err(error());
        }
        Ok(Self {
            handle,
            threads: unsafe { lxmf_hip_threads(handle) },
            name: unsafe {
                CStr::from_ptr(lxmf_hip_name(handle))
                    .to_string_lossy()
                    .into_owned()
            },
        })
    }
}
impl Backend for Hip {
    fn describe(&self) -> String {
        self.name.clone()
    }
    fn threads(&self) -> u32 {
        self.threads
    }
    fn batch(&self) -> u64 {
        64
    }
    fn init(&mut self, keys: &[u32]) -> Result<(), String> {
        if unsafe { lxmf_hip_init(self.handle, keys.as_ptr()) } == 0 {
            Ok(())
        } else {
            Err(error())
        }
    }
    fn launch(&mut self, a: &LaunchArgs) -> Result<(Vec<(u32, u64)>, Vec<u32>), String> {
        let mut count = 0;
        let mut hits = vec![0u64; a.max_hits as usize * 2];
        let mut dump = vec![0u32; a.dump_threads.max(1) as usize * 64 * 8];
        let result = unsafe {
            lxmf_hip_launch(
                self.handle,
                a.iters,
                a.ed.as_ptr(),
                a.name_hash.as_ptr(),
                a.want.as_ptr(),
                a.mask.as_ptr(),
                a.q.as_ptr(),
                a.max_hits,
                a.dump_threads,
                &mut count,
                hits.as_mut_ptr(),
                dump.as_mut_ptr(),
            )
        };
        if result != 0 {
            return Err(error());
        }
        let found = (0..count.min(a.max_hits) as usize)
            .map(|i| (hits[i * 2] as u32, hits[i * 2 + 1]))
            .collect();
        if a.dump_threads == 0 {
            dump.clear();
        }
        Ok((found, dump))
    }
}
