//! WebGPU device manager, hardware discovery, and micro-probe verification.

use std::sync::{Arc, Mutex, OnceLock};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Error, Debug)]
pub enum DeviceError {
    #[error("No compatible WebGPU adapter found on system")]
    NoAdapterFound,
    #[error("Failed to request WebGPU device: {0}")]
    RequestDeviceFailed(String),
    #[error("Micro-probe compute shader execution failed: {0}")]
    MicroProbeFailed(String),
    #[error("Buffer mapping failed: {0}")]
    BufferMapFailed(String),
    #[error("GPU did not complete within {timeout_s}s: {detail}. The GPU may be hung by another process or the driver may be stuck. Retry with gpu_timeout_s set higher, or fit with task_type='CPU' (and check your GPU driver) to bypass the GPU.")]
    Timeout { timeout_s: u64, detail: String },
}

/// Metadata and performance limits of the active compute hardware.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeviceInfo {
    pub name: String,
    pub backend: String,
    pub device_type: String,
    pub is_gpu: bool,
    pub max_buffer_size: u64,
    pub max_compute_workgroup_size_x: u32,
    pub max_compute_invocations_per_workgroup: u32,
    pub max_storage_buffer_binding_size: u64,
    /// How this device was chosen: "gpu", "cpu" (requested/auto), or "fallback" (GPU init failed).
    pub source: String,
    /// Why the GPU is not in use (empty when running on GPU).
    pub reason: String,
}

impl DeviceInfo {
    /// Returns default device info representing CPU fallback mode.
    pub fn cpu_fallback() -> Self {
        Self {
            name: "CPU (Rayon Fallback)".to_string(),
            backend: "CPU".to_string(),
            device_type: "Cpu".to_string(),
            is_gpu: false,
            max_buffer_size: u64::MAX,
            max_compute_workgroup_size_x: 1024,
            max_compute_invocations_per_workgroup: 1024,
            max_storage_buffer_binding_size: u64::MAX,
            source: "cpu".to_string(),
            reason: String::new(),
        }
    }

    /// One-line human-readable summary, e.g. for diagnostics().
    pub fn summary(&self) -> String {
        if self.is_gpu {
            format!("GPU: {} ({}, {})", self.name, self.backend, self.device_type)
        } else if self.reason.is_empty() {
            format!("CPU: {}", self.name)
        } else {
            format!("CPU fallback: {}", self.reason)
        }
    }
}

/// Encapsulates the initialized WebGPU device, execution queue, and hardware metadata.
#[derive(Debug, Clone)]
pub struct GpuContext {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub adapter_info: wgpu::AdapterInfo,
    pub info: DeviceInfo,
}

impl GpuContext {
    /// Discovers an available WebGPU adapter (prioritizing Vulkan, Metal, DX12),
    /// initializes a device with downlevel limits, and runs a compute micro-probe.
    pub fn init() -> Result<Self, DeviceError> {
        let instance = wgpu::Instance::default();

        let adapter_opt = futures::executor::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        })).ok().or_else(|| {
            // Secondary fallback: attempt any backend (e.g. GL or CPU / llvmpipe)
            let fallback_instance = wgpu::Instance::default();
            futures::executor::block_on(fallback_instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                force_fallback_adapter: false,
            })).ok()
        });

        let adapter = adapter_opt.ok_or(DeviceError::NoAdapterFound)?;
        let adapter_info = adapter.get_info();

        let mut desc = wgpu::DeviceDescriptor::default();
        desc.label = Some("catboost-webgpu-device");
        let mut limits = wgpu::Limits::downlevel_defaults();
        limits.max_storage_buffers_per_shader_stage = adapter
            .limits()
            .max_storage_buffers_per_shader_stage
            .max(limits.max_storage_buffers_per_shader_stage);
        desc.required_limits = limits;

        let (device, queue) = futures::executor::block_on(adapter.request_device(&desc))
            .map_err(|e| DeviceError::RequestDeviceFailed(e.to_string()))?;

        // Run compute micro-probe to verify device compute pipeline execution
        run_micro_probe(&device, &queue)?;

        let limits = adapter.limits();
        let is_gpu = match adapter_info.device_type {
            wgpu::DeviceType::DiscreteGpu
            | wgpu::DeviceType::IntegratedGpu
            | wgpu::DeviceType::VirtualGpu => true,
            _ => false,
        };

        let info = DeviceInfo {
            name: adapter_info.name.clone(),
            backend: format!("{:?}", adapter_info.backend),
            device_type: format!("{:?}", adapter_info.device_type),
            is_gpu,
            max_buffer_size: limits.max_buffer_size,
            max_compute_workgroup_size_x: limits.max_compute_workgroup_size_x,
            max_compute_invocations_per_workgroup: limits.max_compute_invocations_per_workgroup,
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size as u64,
            source: "gpu".to_string(),
            reason: String::new(),
        };

        Ok(Self {
            device: Arc::new(device),
            queue: Arc::new(queue),
            adapter_info,
            info,
        })
    }
}

/// Executes a micro-probe compute shader to verify GPU execution and polling.
pub fn run_micro_probe(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<(), DeviceError> {
    let probe_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("probe_compute_shader"),
        source: wgpu::ShaderSource::Wgsl(
            r#"
            @group(0) @binding(0) var<storage, read_write> test_buf: array<u32>;

            @compute @workgroup_size(1)
            fn main(@builtin(global_invocation_id) id: vec3<u32>) {
                test_buf[id.x] = test_buf[id.x] * 2u;
            }
            "#.into(),
        ),
    });

    let storage_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("probe_storage_buf"),
        size: 4,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let staging_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("probe_staging_buf"),
        size: 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let input_val: [u32; 1] = [42];
    queue.write_buffer(&storage_buffer, 0, bytemuck::cast_slice(&input_val));

    let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("probe_bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });

    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("probe_bg"),
        layout: &bind_group_layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: storage_buffer.as_entire_binding(),
        }],
    });

    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("probe_pl"),
        bind_group_layouts: &[Some(&bind_group_layout)],
        immediate_size: 0,
    });

    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("probe_pipeline"),
        layout: Some(&pipeline_layout),
        module: &probe_shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("probe_encoder"),
    });

    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("probe_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }

    encoder.copy_buffer_to_buffer(&storage_buffer, 0, &staging_buffer, 0, 4);
    queue.submit(Some(encoder.finish()));

    let buffer_slice = staging_buffer.slice(..);
    let (sender, receiver) = futures::channel::oneshot::channel();
    buffer_slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });

    device.poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| DeviceError::MicroProbeFailed(format!("Device poll failed: {:?}", e)))?;

    let map_res = futures::executor::block_on(receiver)
        .map_err(|e| DeviceError::MicroProbeFailed(format!("Channel error: {:?}", e)))?
        .map_err(|e| DeviceError::BufferMapFailed(format!("MapAsync error: {:?}", e)))?;

    let _ = map_res;
    let data = buffer_slice.get_mapped_range();
    let result: &[u32] = bytemuck::cast_slice(&data);
    let output = result[0];
    drop(data);
    staging_buffer.unmap();

    if output != 84 {
        return Err(DeviceError::MicroProbeFailed(format!(
            "Micro-probe assertion failed: expected 84, got {}",
            output
        )));
    }

    Ok(())
}

static GPU_CONTEXT: OnceLock<Option<Arc<GpuContext>>> = OnceLock::new();
/// Reason GPU initialization failed (empty when no failure). Set exactly once with the context.
static GPU_INIT_REASON: Mutex<String> = Mutex::new(String::new());
static CPU_FALLBACK_REASON: Mutex<String> = Mutex::new(String::new());
static DEVICE_LOGGED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Returns the shared GPU context, initialized on first invocation.
/// Returns None if no compatible device is found or probe fails
/// (the failure reason is retained by [`gpu_fallback_reason`]).
pub fn get_or_init_gpu_context() -> Option<Arc<GpuContext>> {
    GPU_CONTEXT
        .get_or_init(|| {
            match GpuContext::init() {
                Ok(ctx) => {
                    if let Ok(mut r) = GPU_INIT_REASON.lock() {
                        r.clear();
                    }
                    Some(Arc::new(ctx))
                }
                Err(err) => {
                    if let Ok(mut r) = GPU_INIT_REASON.lock() {
                        *r = err.to_string();
                    }
                    None
                }
            }
        })
        .clone()
}

/// Returns why GPU initialization failed (empty string if the GPU initialized fine or is unused).
pub fn gpu_fallback_reason() -> String {
    GPU_INIT_REASON.lock().map(|r| r.clone()).unwrap_or_default()
}

/// Records why a CPU fallback decision was made (first reason wins within a run).
pub fn record_cpu_fallback(reason: impl Into<String>) {
    if let Ok(mut r) = CPU_FALLBACK_REASON.lock() {
        if r.is_empty() {
            *r = reason.into();
        }
    }
}

/// Clears the run-scoped CPU-fallback reason (called at the start of each fit).
pub fn clear_cpu_fallback() {
    if let Ok(mut r) = CPU_FALLBACK_REASON.lock() {
        r.clear();
    }
}

/// Returns the recorded CPU-fallback reason ("" if none recorded).
pub fn cpu_fallback_reason() -> String {
    CPU_FALLBACK_REASON.lock().map(|r| r.clone()).unwrap_or_default()
}

/// When true, GPU-enabled runs must raise on GPU errors instead of degrading
/// to CPU results. Thread-local so `py.allow_threads` keeps the value correct.
pub fn strict_gpu() -> bool {
    STRICT_GPU.with(|s| s.get())
}

/// Sets [`strict_gpu`] for the current thread; returns the previous value.
pub fn set_strict_gpu(v: bool) -> bool {
    STRICT_GPU.with(|s| s.replace(v))
}

thread_local! {
    static STRICT_GPU: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Default per-run GPU completion watchdog, in seconds (override with gpu_timeout_s).
pub const DEFAULT_GPU_TIMEOUT_S: u64 = 60;

/// Returns the GPU completion timeout in seconds for the current thread
/// (set once per fit/predict run; defaults to [`DEFAULT_GPU_TIMEOUT_S`]).
pub fn gpu_timeout_s() -> u64 {
    GPU_TIMEOUT_S.with(|t| t.get())
}

/// Sets the GPU completion timeout for the current thread; returns the previous value.
pub fn set_gpu_timeout_s(v: u64) -> u64 {
    GPU_TIMEOUT_S.with(|t| t.replace(v))
}

thread_local! {
    static GPU_TIMEOUT_S: std::cell::Cell<u64> = const { std::cell::Cell::new(DEFAULT_GPU_TIMEOUT_S) };
}

/// Returns true if a functional WebGPU device is available and verified.
pub fn is_webgpu_available() -> bool {
    get_or_init_gpu_context().is_some()
}

/// Returns the active compute device information, falling back gracefully to CPU metadata.
pub fn get_device_info() -> DeviceInfo {
    if let Some(ctx) = get_or_init_gpu_context() {
        ctx.info.clone()
    } else {
        let mut info = DeviceInfo::cpu_fallback();
        info.reason = gpu_fallback_reason();
        info.source = "fallback".to_string();
        info
    }
}

/// Logs the device decision exactly once per process (first get_device_info call).
pub fn ensure_device_decision_logged() {
    use std::sync::atomic::Ordering;
    if DEVICE_LOGGED.swap(true, Ordering::Relaxed) {
        return;
    }
    let info = get_device_info();
    if info.is_gpu {
        eprintln!("[catboost-webgpu] device: {}", info.summary());
    } else if info.reason.is_empty() {
        eprintln!(
            "[catboost-webgpu] device: {} (CPU; set task_type='GPU' or install a working Vulkan driver to use the GPU)",
            info.name
        );
    } else {
        eprintln!("[catboost-webgpu] device: {}", info.summary());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_device_discovery_and_info() {
        let info = get_device_info();
        println!("Detected device: {} (is_gpu={}, backend={})", info.name, info.is_gpu, info.backend);
        assert!(!info.name.is_empty());
        assert!(!info.backend.is_empty());
    }

    #[test]
    fn test_micro_probe_standalone() {
        if let Ok(ctx) = GpuContext::init() {
            assert!(ctx.info.is_gpu);
            assert_eq!(ctx.info.backend, "Vulkan");
        }
    }

    #[test]
    fn test_cpu_fallback_info() {
        let fallback = DeviceInfo::cpu_fallback();
        assert!(!fallback.is_gpu);
        assert_eq!(fallback.backend, "CPU");
        assert_eq!(fallback.name, "CPU (Rayon Fallback)");
    }
}
