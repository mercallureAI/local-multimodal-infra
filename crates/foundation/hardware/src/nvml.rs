//! GPU memory through NVML, the driver's management library (loaded at run
//! time: `libnvidia-ml.so.1` / `nvml.dll`; absent without an NVIDIA driver,
//! and in a container without the `utility` driver capability).

use local_core::CudaDeviceSpec;
use std::{ffi::c_char, os::raw::c_uint, sync::OnceLock};

type Device = *mut std::ffi::c_void;

#[repr(C)]
#[derive(Default)]
struct Memory {
    total: u64,
    free: u64,
    used: u64,
}

struct Nvml {
    _library: libloading::Library,
    count: unsafe extern "C" fn(*mut c_uint) -> i32,
    handle: unsafe extern "C" fn(c_uint, *mut Device) -> i32,
    memory: unsafe extern "C" fn(Device, *mut Memory) -> i32,
    name: unsafe extern "C" fn(Device, *mut c_char, c_uint) -> i32,
}

// NVML is thread-safe; the function pointers live as long as the library.
unsafe impl Send for Nvml {}
unsafe impl Sync for Nvml {}

const NAMES: &[&str] = if cfg!(windows) {
    &["nvml.dll"]
} else {
    &["libnvidia-ml.so.1", "libnvidia-ml.so"]
};

fn nvml() -> Option<&'static Nvml> {
    static NVML: OnceLock<Option<Nvml>> = OnceLock::new();
    NVML.get_or_init(|| {
        let library = NAMES
            .iter()
            .find_map(|name| unsafe { libloading::Library::new(*name) }.ok())?;
        unsafe {
            let init: libloading::Symbol<unsafe extern "C" fn() -> i32> =
                library.get(b"nvmlInit_v2\0").ok()?;
            if init() != 0 {
                return None;
            }
            let count = *library.get(b"nvmlDeviceGetCount_v2\0").ok()?;
            let handle = *library.get(b"nvmlDeviceGetHandleByIndex_v2\0").ok()?;
            let memory = *library.get(b"nvmlDeviceGetMemoryInfo\0").ok()?;
            let name = *library.get(b"nvmlDeviceGetName\0").ok()?;
            Some(Nvml {
                _library: library,
                count,
                handle,
                memory,
                name,
            })
        }
    })
    .as_ref()
}

/// Memory of one GPU, in MiB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuMemory {
    pub total_mb: u64,
    pub free_mb: u64,
}

/// Memory of GPU `index` (as NVML numbers them: in a container, the GPUs it
/// was given), or None without NVML.
pub fn gpu_memory(index: u32) -> Option<GpuMemory> {
    let nvml = nvml()?;
    unsafe {
        let mut device: Device = std::ptr::null_mut();
        if (nvml.handle)(index, &mut device) != 0 {
            return None;
        }
        let mut memory = Memory::default();
        if (nvml.memory)(device, &mut memory) != 0 {
            return None;
        }
        Some(GpuMemory {
            total_mb: memory.total >> 20,
            free_mb: memory.free >> 20,
        })
    }
}

/// Every NVIDIA GPU NVML sees, with its name and memory.
pub fn cuda_devices() -> Vec<CudaDeviceSpec> {
    let Some(nvml) = nvml() else {
        return Vec::new();
    };
    let mut count: c_uint = 0;
    if unsafe { (nvml.count)(&mut count) } != 0 {
        return Vec::new();
    }
    (0..count)
        .filter_map(|index| {
            let memory = gpu_memory(index)?;
            let mut device: Device = std::ptr::null_mut();
            let mut name = [0 as c_char; 96];
            let name = unsafe {
                if (nvml.handle)(index, &mut device) == 0
                    && (nvml.name)(device, name.as_mut_ptr(), name.len() as c_uint) == 0
                {
                    std::ffi::CStr::from_ptr(name.as_ptr())
                        .to_string_lossy()
                        .into_owned()
                } else {
                    String::new()
                }
            };
            Some(CudaDeviceSpec {
                index,
                name,
                total_vram_mb: memory.total_mb,
                free_vram_mb: Some(memory.free_mb),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs on any machine: with an NVIDIA driver it reports sane numbers,
    /// without one nothing.
    #[test]
    fn gpu_memory_is_sane_or_absent() {
        for device in cuda_devices() {
            let free = device.free_vram_mb.unwrap();
            assert!(
                device.total_vram_mb > 0 && free <= device.total_vram_mb,
                "{device:?}"
            );
            eprintln!("{device:?}");
        }
    }
}
