//! 장치 선택과 dtype 정책.
//! 순서는 logis-center `utils/device_utils.rs` 와 같습니다: CUDA → ROCm → Metal → Vulkan → CPU.
//! Metal 을 Vulkan 앞에 둡니다. 맥의 Vulkan(MoltenVK)은 Metal 위에서 도는 변환 층이기 때문입니다.
//! 장치가 없거나 기능이 빠졌으면 다음 후보로 넘어가고, 열기에 실패한 이유는 한 줄로 남깁니다.

use anyhow::{Result, anyhow, bail};
pub use candle_core::accel::NvidiaGen;
use candle_core::{DType, Device};

/// CUDA 장치의 NVIDIA GPU 세대(`blackwell`, `hopper`, `ada`, `ampere`, `turing`)를 돌려줍니다.
pub fn nvidia_gen(device: &Device) -> Option<NvidiaGen> {
    device.nvidia_gen()
}

/// 장치 선택 환경 변수: `auto`(기본) · `cuda` · `rocm` · `metal` · `vulkan` · `cpu`
pub const DEVICE_ENV: &str = "ZOROGRAVITY_DEVICE";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DevicePref {
    Auto,
    Cuda,
    Rocm,
    Metal,
    Vulkan,
    Cpu,
}

impl DevicePref {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "cuda" | "nvidia" => Ok(Self::Cuda),
            "rocm" | "hip" => Ok(Self::Rocm),
            "metal" => Ok(Self::Metal),
            "vulkan" => Ok(Self::Vulkan),
            "cpu" => Ok(Self::Cpu),
            other => bail!("{DEVICE_ENV}={other:?}: auto, cuda, rocm, metal, vulkan, cpu 중 하나여야 합니다"),
        }
    }

    pub fn from_env() -> Result<Self> {
        match crate::env::var("DEVICE").ok_or(()) {
            Ok(v) => Self::parse(&v),
            Err(_) => Ok(Self::Auto),
        }
    }
}

/// 환경 변수 `BLUEPRINT_DEVICE` 에 따라 장치를 엽니다.
pub fn select_device() -> Result<Device> {
    select_device_with(DevicePref::from_env()?)
}

pub fn select_device_with(pref: DevicePref) -> Result<Device> {
    match pref {
        DevicePref::Cpu => Ok(Device::Cpu),
        DevicePref::Cuda => open_cuda()?.ok_or_else(|| {
            anyhow!("CUDA 장치를 열 수 없습니다. cuda 기능으로 빌드했는지, NVIDIA 드라이버가 있는지 확인하세요 (zoro-gravity docs/gpu-backends.md)")
        }),
        DevicePref::Rocm => open_rocm()?.ok_or_else(|| {
            anyhow!("ROCm 장치를 열 수 없습니다. rocm 기능으로 빌드했는지, HIP SDK 와 드라이버가 있는지 확인하세요 (zoro-gravity docs/gpu-backends.md)")
        }),
        DevicePref::Metal => open_metal()?.ok_or_else(|| {
            anyhow!("Metal 장치를 쓸 수 없습니다. metal 기능으로 빌드했는지, Apple Silicon 맥인지 확인하세요 (zoro-gravity docs/gpu-backends.md)")
        }),
        DevicePref::Vulkan => open_vulkan()?
            .ok_or_else(|| anyhow!("Vulkan 장치가 없습니다. Vulkan 로더(vulkan-1.dll, libvulkan)와 GPU 드라이버를 확인하세요")),
        DevicePref::Auto => {
            let tag = crate::env::accel_tag();
            match open_cuda() {
                Ok(Some(d)) => return Ok(d),
                Ok(None) => {}
                Err(e) => eprintln!("{tag} CUDA 장치 열기 실패 → ROCm 으로 넘어갑니다: {e}"),
            }
            match open_rocm() {
                Ok(Some(d)) => return Ok(d),
                Ok(None) => {}
                Err(e) => eprintln!("{tag} ROCm 장치 열기 실패 → Metal 로 넘어갑니다: {e}"),
            }
            match open_metal() {
                Ok(Some(d)) => return Ok(d),
                Ok(None) => {}
                Err(e) => eprintln!("{tag} Metal 장치 열기 실패 → Vulkan 으로 넘어갑니다: {e}"),
            }
            match open_vulkan() {
                Ok(Some(d)) => return Ok(d),
                Ok(None) => {}
                Err(e) => eprintln!("{tag} Vulkan 장치 열기 실패 → CPU 로 실행합니다: {e}"),
            }
            Ok(Device::Cpu)
        }
    }
}

/// 쓸 GPU 번호를 직접 정하는 환경 변수. 없으면 여유 VRAM 이 가장 많은 GPU 를 고릅니다 (Metal 은 0번).
pub const GPU_ENV: &str = "ZOROGRAVITY_GPU";

#[cfg_attr(not(any(test, feature = "cuda", feature = "rocm", feature = "metal", feature = "vulkan")), allow(dead_code))]
fn parse_gpu(s: &str) -> Result<usize> {
    s.trim().parse().map_err(|_| anyhow!("{GPU_ENV}={s:?}: 0 이상의 GPU 번호여야 합니다"))
}

#[cfg_attr(not(any(feature = "cuda", feature = "rocm", feature = "metal", feature = "vulkan")), allow(dead_code))]
fn gpu_override() -> Result<Option<usize>> {
    crate::env::var("GPU").ok_or(()).ok().filter(|v| !v.trim().is_empty()).map(|v| parse_gpu(&v)).transpose()
}

/// 여유 VRAM 이 가장 많은 GPU (logis-center `get_best_device_info` 와 같음). 같으면 앞 번호이고, 모두 재지 못했으면 0번입니다.
#[cfg_attr(not(any(feature = "cuda", feature = "rocm")), allow(dead_code))]
fn best_gpu(free: &[(usize, u64)]) -> usize {
    let tag = crate::env::accel_tag();
    for (id, bytes) in free {
        eprintln!("{tag} GPU {id}: 여유 VRAM {:.2} GB", *bytes as f64 / 1e9);
    }
    let mut best = (0, 0);
    for &(id, bytes) in free {
        if bytes > best.1 {
            best = (id, bytes);
        }
    }
    if free.len() > 1 {
        eprintln!("{tag} GPU {} 을 씁니다", best.0);
    }
    best.0
}

#[cfg(feature = "cuda")]
fn open_cuda() -> Result<Option<Device>> {
    /// 살펴볼 GPU 수의 상한
    const MAX_GPUS: usize = 8;
    if let Some(id) = gpu_override()? {
        return Ok(Some(Device::new_cuda(id)?));
    }
    // 포크의 CUDA 는 장치 수를 알려 주지 않아서 열리는 데까지 엽니다. 고르지 않은 장치는 여기서 닫힙니다.
    let mut devices: Vec<Device> = (0..MAX_GPUS).map_while(|id| Device::new_cuda(id).ok()).collect();
    if devices.is_empty() {
        return Ok(Some(Device::new_cuda(0)?));
    }
    let free: Vec<(usize, u64)> = devices
        .iter()
        .enumerate()
        .map(|(id, d)| (id, d.mem_info().ok().flatten().map_or(0, |(free, _)| free as u64)))
        .collect();
    Ok(Some(devices.swap_remove(best_gpu(&free))))
}

#[cfg(not(feature = "cuda"))]
fn open_cuda() -> Result<Option<Device>> {
    Ok(None)
}

/// ROCm 버퍼 캐시 한도를 정하는 포크의 환경 변수
#[cfg(feature = "rocm")]
const ROCM_BUFFER_CACHE_ENV: &str = "CANDLE_ROCM_ALLOC_CACHE_MB";
/// 프리필의 임시 버퍼(한 장에 90 MB)만으로 포크의 기본 한도 256 MiB 가 차서, 이어지는 작은 버퍼가 캐시에 들어가지 못합니다.
/// 그러면 할당마다 앞선 GPU 작업을 기다려서 글쓰기가 토큰당 42 ms 까지 느려집니다 (1 GiB 에서 36 ms, 그 이상은 그대로).
/// 올라온 가중치를 내릴 때 함께 비워지고, 메모리가 모자라면 할당이 캐시를 먼저 돌려줍니다.
#[cfg(feature = "rocm")]
const ROCM_BUFFER_CACHE_MB: &str = "1024";

#[cfg(feature = "rocm")]
fn open_rocm() -> Result<Option<Device>> {
    let count = candle_rocm::device_count().unwrap_or(0);
    if count == 0 {
        return Ok(None);
    }
    if std::env::var_os(ROCM_BUFFER_CACHE_ENV).is_none() {
        std::env::set_var(ROCM_BUFFER_CACHE_ENV, ROCM_BUFFER_CACHE_MB);
    }
    let id = match gpu_override()? {
        Some(id) => id,
        None => {
            let free: Vec<(usize, u64)> = (0..count).map(|id| (id, candle_rocm::mem_info(id).map_or(0, |(free, _)| free as u64))).collect();
            best_gpu(&free)
        }
    };
    let dev = Device::new_rocm(id)?;
    ROCM_USED.store(true, std::sync::atomic::Ordering::Relaxed);
    Ok(Some(dev))
}

#[cfg(not(feature = "rocm"))]
fn open_rocm() -> Result<Option<Device>> {
    Ok(None)
}

/// [`metal_kernels_error`] 의 허용 오차
#[cfg(feature = "metal")]
const METAL_KERNEL_TOL: f32 = 1e-3;

/// Metal 의 행렬곱 · softmax · silu 를 CPU 와 비교합니다.
///
/// 포크의 Metal 커널은 Apple GPU 를 전제로 합니다. Intel 맥에서는 장치가 열리고 복사 · 평균도 맞지만 행렬곱, softmax, Q8_0 곱은
/// 오류 없이 틀린 값을 냅니다 (macos-15-intel 측정, docs/gpu-backends.md 2.2절). 모델이 조용히 틀리지 않도록 쓰기 전에 봅니다.
#[cfg(feature = "metal")]
fn metal_kernels_error(device: &Device) -> Result<f32> {
    use candle_core::Tensor;
    use candle_nn::ops::{silu, softmax_last_dim};

    use super::verify::{det_normal, rel_err};

    const N: usize = 32;
    let cpu = Device::Cpu;
    let a = Tensor::from_vec(det_normal(N * N, 41), (N, N), &cpu)?;
    let b = Tensor::from_vec(det_normal(N * N, 42), (N, N), &cpu)?;
    let (x, y) = (a.to_device(device)?, b.to_device(device)?);
    let errors = [
        rel_err(&x.matmul(&y)?.to_device(&cpu)?, &a.matmul(&b)?)?,
        rel_err(&softmax_last_dim(&x)?.to_device(&cpu)?, &softmax_last_dim(&a)?)?,
        rel_err(&silu(&x)?.to_device(&cpu)?, &silu(&a)?)?,
    ];
    Ok(errors.into_iter().fold(0.0, f32::max))
}

/// 쓸 수 없는 Metal 은 없는 장치로 봅니다. `auto` 는 다음 후보로 넘어가고, `metal` 을 직접 골랐으면 오류입니다.
/// 포크의 `Device::new_metal` 은 장치가 없으면 오류를 돌려주지 않고 패닉합니다 (GPU 없는 가상 맥).
#[cfg(feature = "metal")]
fn open_metal() -> Result<Option<Device>> {
    let id = gpu_override()?.unwrap_or(0);
    let device = match std::panic::catch_unwind(|| Device::new_metal(id)) {
        Ok(device) => device?,
        Err(_) => return Ok(None),
    };
    let usable = super::verify::trusted(&device, "metal_kernels", METAL_KERNEL_TOL, || metal_kernels_error(&device));
    Ok(usable.then_some(device))
}

#[cfg(not(feature = "metal"))]
fn open_metal() -> Result<Option<Device>> {
    Ok(None)
}

#[cfg(feature = "vulkan")]
fn open_vulkan() -> Result<Option<Device>> {
    let count = candle_core::vulkan_backend::device_count().unwrap_or(0);
    if count == 0 {
        return Ok(None);
    }
    if let Some(id) = gpu_override()? {
        return Ok(Some(Device::new_vulkan(id)?));
    }
    let probe_count = count.min(8);
    if probe_count == 1 {
        return Ok(Some(Device::new_vulkan(0)?));
    }
    // 외장 GPU > 내장 GPU > 가상 > 기타 > 소프트웨어(CPU) 순으로 우선하고, 같은 계층 안에서 여유 VRAM 이 큰 장치를 고릅니다.
    let mut best: Option<((u8, u64), Device)> = None;
    for id in 0..probe_count {
        if let Ok(d) = Device::new_vulkan(id) {
            let tier: u8 = match d.as_vulkan_device().map(|v| v.device_type()) {
                Ok("discrete") => 4,
                Ok("integrated") => 3,
                Ok("virtual") => 2,
                Ok("other") => 1,
                _ => 0,
            };
            let free = d.mem_info().ok().flatten().map_or(0, |(f, _)| f as u64);
            let rank = (tier, free);
            if best.as_ref().is_none_or(|(b_rank, _)| rank > *b_rank) {
                best = Some((rank, d));
            }
        }
    }
    match best {
        Some((_, d)) => Ok(Some(d)),
        None => Ok(Some(Device::new_vulkan(0)?)),
    }
}

#[cfg(not(feature = "vulkan"))]
fn open_vulkan() -> Result<Option<Device>> {
    Ok(None)
}

/// 모델 가중치·어텐션 계산 dtype. logis-center 와 같습니다: ROCm 은 BF16, 그 밖은 F32.
/// Zoro-1 판단 헤드(jev_head)는 명세대로 항상 F32 입니다. (`ai::jev_head` 참고)
pub fn model_dtype(device: &Device) -> DType {
    match device {
        Device::Rocm(_) => DType::BF16,
        _ => DType::F32,
    }
}

/// 일반(양자화하지 않은) 가중치를 올릴 dtype 을 정하는 환경 변수: `f32` 면 BF16 · F16 으로 저장된 가중치도 F32 로 넓혀 올립니다.
pub const DENSE_ENV: &str = "ZOROGRAVITY_DENSE";

/// BF16 · F16 으로 저장된 일반 가중치를 올릴 dtype. 기본은 [`model_dtype`] 이고, `BLUEPRINT_DENSE=f32` 면 F32 입니다.
/// RX 6600 (gfx1032) 에서는 BF16 행렬곱에 하드웨어가 없어 F32 가 더 빠르고 원본 값 그대로 계산합니다 (gocr 비전 125 → 87 s,
/// `docs/verification.md` 15절). VRAM 은 두 배라 기본은 그대로 둡니다.
pub fn dense_dtype(device: &Device) -> DType {
    static F32: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *F32.get_or_init(|| crate::env::var("DENSE").is_some_and(|v| v.trim().eq_ignore_ascii_case("f32"))) {
        DType::F32
    } else if matches!(device, Device::Vulkan(_)) {
        // Vulkan uses mixed F32 x BF16 coalesced vec4 kernels (half VRAM and memory bandwidth).
        DType::BF16
    } else {
        model_dtype(device)
    }
}

/// 정상 종료 경로를 타게 하는 환경 변수 (`0`). 멈춤을 재현할 때만 씁니다.
pub const FAST_EXIT_ENV: &str = "ZOROGRAVITY_ROCM_FAST_EXIT";

static ROCM_USED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// 프로세스가 ROCm 장치를 한 번이라도 열었는지 표시합니다.
pub fn mark_rocm_used() {
    ROCM_USED.store(true, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(windows)]
extern "system" {
    fn GetCurrentProcess() -> *mut std::ffi::c_void;
    fn TerminateProcess(process: *mut std::ffi::c_void, code: u32) -> i32;
}

/// ROCm 을 한 번이라도 사용한 Windows 프로세스를 안전하게 종료합니다 (`&Device` 핸들이 없어도 호출 가능).
pub fn rocm_exit_now_if_used(code: u32) {
    use std::io::Write;
    if !ROCM_USED.load(std::sync::atomic::Ordering::Relaxed)
        || crate::env::var("ROCM_FAST_EXIT").is_some_and(|v| v.trim() == "0")
    {
        return;
    }
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    #[cfg(windows)]
    unsafe {
        TerminateProcess(GetCurrentProcess(), code);
    }
    #[cfg(not(windows))]
    let _ = code;
}

/// ROCm 을 쓴 Windows 프로세스를 끝냅니다. `main` 의 마지막에 부릅니다. 그 밖의 장치에서는 아무것도 하지 않고 돌아옵니다.
///
/// `ExitProcess` 는 다른 스레드를 먼저 끝낸 뒤 DLL 을 내리는데, `rocblas.dll` 의 종료 처리가 `amdhip64` 를 부르고
/// `amdhip64` 는 이미 사라진 HIP 런타임 스레드를 기다리며 무한히 돕니다. 이렇게 멈춘 프로세스는 코어 하나를 계속 쓰고 `taskkill` 로도 끝나지 않습니다
/// (logis-center 측정 68번 중 2번, zorogravity 에서도 재현). GPU 작업을 끝내고 출력을 비운 뒤 DLL 해제를 건너뛰어 끝냅니다.
pub fn finish_process(device: &Device, code: u32) {
    if matches!(device, Device::Rocm(_)) {
        mark_rocm_used();
        let _ = device.synchronize_all();
    }
    if !matches!(device, Device::Rocm(_)) {
        return;
    }
    rocm_exit_now_if_used(code);
}

pub fn is_gpu(device: &Device) -> bool {
    matches!(device, Device::Cuda(_) | Device::Rocm(_) | Device::Metal(_) | Device::Vulkan(_))
}

pub fn backend_name(device: &Device) -> &'static str {
    match device {
        Device::Cuda(_) => "cuda",
        Device::Rocm(_) => "rocm",
        Device::Metal(_) => "metal",
        Device::Vulkan(_) => "vulkan",
        Device::Cpu => "cpu",
        _ => "other",
    }
}

/// 백엔드와 장치 번호(ordinal)를 포함한 표시 이름 (예: `rocm:0`, `vulkan:1`, `cpu`).
pub fn device_label(device: &Device) -> String {
    match device.location() {
        candle_core::DeviceLocation::Cpu => "cpu".to_string(),
        candle_core::DeviceLocation::Cuda { gpu_id } => format!("cuda:{gpu_id}"),
        candle_core::DeviceLocation::Rocm { gpu_id } => format!("rocm:{gpu_id}"),
        candle_core::DeviceLocation::Metal { gpu_id } => format!("metal:{gpu_id}"),
        candle_core::DeviceLocation::Vulkan { gpu_id } => format!("vulkan:{gpu_id}"),
        candle_core::DeviceLocation::OpenCl { gpu_id } => format!("opencl:{gpu_id}"),
    }
}

/// 장치의 GPU 순번(ordinal). CPU 이면 0.
pub fn device_ordinal(device: &Device) -> usize {
    match device.location() {
        candle_core::DeviceLocation::Cpu => 0,
        candle_core::DeviceLocation::Cuda { gpu_id }
        | candle_core::DeviceLocation::Rocm { gpu_id }
        | candle_core::DeviceLocation::Metal { gpu_id }
        | candle_core::DeviceLocation::Vulkan { gpu_id }
        | candle_core::DeviceLocation::OpenCl { gpu_id } => gpu_id,
    }
}

/// 추론 구간 사이 유휴 GPU 메모리 풀을 보수적으로 정리합니다.
///
/// CUDA · ROCm 에서는 유휴 풀이 320 MiB 이상 쌓였을 때만 256 MiB 핫 풀을 남기고 돌려주어,
/// 매 턴마다 할당기 트림(`cuMemPoolTrimTo` / `hipMallocAsync`)으로 인한 파이프라인 스톨을 방지합니다.
pub fn trim_idle_gpu_pool(device: &Device) {
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    const HIGH_WATER: usize = 320 << 20;
    #[cfg(any(feature = "rocm", feature = "cuda"))]
    const KEEP_HOT: usize = 256 << 20;
    match device {
        #[cfg(feature = "rocm")]
        Device::Rocm(rd) => {
            if rd.pool_idle_bytes().unwrap_or(0) >= HIGH_WATER {
                let _ = rd.trim_memory_pool_to(KEEP_HOT);
            }
        }
        #[cfg(feature = "cuda")]
        Device::Cuda(cd) => {
            if cd.pool_idle_bytes().unwrap_or(0) >= HIGH_WATER {
                let _ = cd.trim_memory_pool(KEEP_HOT);
            }
        }
        #[cfg(feature = "vulkan")]
        Device::Vulkan(vd) => {
            const VK_HIGH_WATER: usize = 64 << 20;
            if vd.pooled_bytes() >= VK_HIGH_WATER {
                let _ = vd.trim_memory_pool();
            }
        }
        _ => {}
    }
}

/// 장치 시험(`device_` 로 시작하고 `#[ignore]` 가 붙은 시험)이 쓸 GPU. `ZOROGRAVITY_DEVICE` / `BLUEPRINT_DEVICE` 로 고릅니다.
/// GPU 를 열지 못하면 실패합니다. 건너뛰고 통과하는 일이 없도록 CI 는 시험이 남긴 `[DEVICE-CHECK]` 줄의 수까지 확인합니다.
#[doc(hidden)]
pub fn test_gpu() -> Device {
    let device = select_device().expect("장치를 열 수 없습니다");
    assert!(is_gpu(&device), "{} 로 GPU 를 고르세요 (지금은 {})", crate::env::var_name("DEVICE"), backend_name(&device));
    device
}

/// Apple GPU 가 아닌 맥에서 Metal 이 거부되는지 확인합니다 (CI `mac-intel` 공용 검증).
#[cfg(feature = "metal")]
#[doc(hidden)]
pub fn check_metal_is_refused() {
    assert!(matches!(select_device_with(DevicePref::Auto).unwrap(), Device::Cpu));
    assert!(select_device_with(DevicePref::Metal).is_err());
    println!("[DEVICE-CHECK] Apple GPU 가 아닌 맥: Metal 을 쓰지 않고 CPU 로 넘어감");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_device_preferences() {
        assert_eq!(DevicePref::parse("").unwrap(), DevicePref::Auto);
        assert_eq!(DevicePref::parse(" AUTO ").unwrap(), DevicePref::Auto);
        assert_eq!(DevicePref::parse("hip").unwrap(), DevicePref::Rocm);
        assert_eq!(DevicePref::parse("Metal").unwrap(), DevicePref::Metal);
        assert_eq!(DevicePref::parse("Vulkan").unwrap(), DevicePref::Vulkan);
        assert_eq!(DevicePref::parse("cpu").unwrap(), DevicePref::Cpu);
        assert_eq!(DevicePref::parse("CUDA").unwrap(), DevicePref::Cuda);
        assert!(DevicePref::parse("opencl").is_err());
    }

    #[test]
    fn the_gpu_with_the_most_free_memory_wins() {
        assert_eq!(best_gpu(&[(0, 2), (1, 8), (2, 4)]), 1);
        assert_eq!(best_gpu(&[(0, 8), (1, 8)]), 0, "같으면 앞 번호입니다");
        assert_eq!(best_gpu(&[(0, 0), (1, 0)]), 0, "재지 못했으면 0번입니다");
        assert_eq!(best_gpu(&[]), 0);
    }

    #[test]
    fn parses_a_gpu_number() {
        assert_eq!(parse_gpu(" 1 ").unwrap(), 1);
        assert!(parse_gpu("first").is_err());
    }

    #[test]
    fn cpu_preference_always_opens_cpu() {
        assert!(matches!(select_device_with(DevicePref::Cpu).unwrap(), Device::Cpu));
    }

    #[test]
    fn auto_never_fails_even_without_gpu() {
        // GPU 가 없는 CI 에서도 auto 는 CPU 로 떨어져야 합니다.
        assert!(select_device_with(DevicePref::Auto).is_ok());
    }

    /// Apple GPU 가 아닌 맥에서 CI 가 돌립니다. Metal 이 열려도 쓰지 않고 CPU 로 넘어가야 합니다.
    #[cfg(feature = "metal")]
    #[test]
    #[ignore = "Apple GPU 가 아닌 맥이 필요합니다"]
    fn metal_is_refused_where_its_kernels_are_wrong() {
        check_metal_is_refused();
    }

    #[test]
    fn model_dtype_follows_logis_policy() {
        assert_eq!(model_dtype(&Device::Cpu), DType::F32);
    }
}
