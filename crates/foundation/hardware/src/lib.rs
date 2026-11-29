use chrono::Utc;
use local_core::{CudaDeviceSpec, DeviceSpec, ResourceSnapshot};
use sysinfo::System;

mod nvml;

pub use nvml::{cuda_devices, gpu_memory, GpuMemory};

pub fn snapshot() -> ResourceSnapshot {
    let mut system = System::new_all();
    system.refresh_memory();
    let total_ram_mb = system.total_memory() / 1024 / 1024;
    let used_ram_mb = system.used_memory() / 1024 / 1024;
    // NVIDIA GPUs through NVML (none when the driver's library is absent).
    let cuda_devices: Vec<CudaDeviceSpec> = cuda_devices();
    ResourceSnapshot {
        cpu_cores: system.cpus().len(),
        total_ram_mb,
        used_ram_mb,
        devices: DeviceSpec {
            has_cuda: !cuda_devices.is_empty(),
            cuda_devices,
            has_dml: cfg!(target_os = "windows"),
        },
        captured_at: Utc::now(),
    }
}
