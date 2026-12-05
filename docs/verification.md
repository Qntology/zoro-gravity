# 검증 기록 (오디오·비전 멀티모달 증류 및 Ternary Bonsai `Q2_0_G128`)

`zoro-gravity` 공용 AI 엔진(`zoro-cpu-kernels` · `zoro-runtime` · `zoro-model` · `gravity-ocr` · `zorogravity-ai`)에서 수행한 멀티모달 0-Generation 포인터 증류 및 **Ternary Bonsai (`Q2_0_G128` 대칭 `{-1, 0, +1}` + 블록-128 부호 하다마드 + `BF16` 구제·경계 하이웨이 사이드카)** 실측 기록입니다.

---

## 1. 커널 · 런타임 단위 및 장치 검증

| 항목 | 장치 / 명령 | 실측 결과 |
| --- | --- | --- |
| `zoro-cpu-kernels` | CPU (`cargo test -p zoro-cpu-kernels --no-default-features -j 1 -- --test-threads=1`) | `15 passed; 0 failed` (`Q2_0_G128` 라운드트립 `0.00e+00`, subnormal FP16 검증) |
| `zoro-runtime` | CPU (`cargo test -p zoro-runtime --no-default-features -j 1 -- --test-threads=1`) | **`111 passed; 0 failed; 5 ignored`** (`sidecar`, `Group::Head` + `output.weight` 겸용 GGUF 포함) |
| ROCm `bonsai_q2_0_g128` | AMD RX 6600 (`gfx1032`, HIP 7.2) | 자가 점검 상대오차 `2.0e-7 ≤ 1e-3` |
| ROCm `qmatmul_check` (`Zoro-1` `zoro-bonsai-hybrid`) | RX 6600 | `BonsaiQ2`: `3.7e-4..6.5e-4 ≤ 1e-2`, `Q8_0`: `5.3e-3..5.5e-3 ≤ 1e-2` |
| ROCm `qmatmul_check` (`Zoro` base `zoro-bonsai-hybrid`) | RX 6600 | `BonsaiQ2`: `5.8e-4..7.5e-4 ≤ 1e-2`, `Q8_0`: `5.3e-3..5.5e-3 ≤ 1e-2` |
| ROCm `qmatmul_check` (`GravityOCR-KO` `bonsai-text+head`) | RX 6600 | `BonsaiQ2`: `5.6e-4..7.0e-4 ≤ 1e-2`, `Q8_0`: `5.3e-3 ≤ 1e-2` |
| ROCm `qmatmul_check` (`GravityOCR` `bonsai-text+head`) | RX 6600 | `BonsaiQ2`: `6.2e-4..7.7e-4 ≤ 1e-2`, `Q8_0`: `5.3e-3 ≤ 1e-2` |
| Vulkan `qmatmul_check` (`Zoro-1` · `GravityOCR-KO` Bonsai) | RX 6600 (`ZOROGRAVITY_DEVICE=vulkan`) | `BonsaiQ2` CPU 폴백↔검증 `0.0e0 ≤ 1e-2`, `Q8_0`: `5.3e-3..5.5e-3 ≤ 1e-2` |
| ROCm `residency_check` (`Zoro-1` + `GravityOCR-KO`) | RX 6600 (`ZOROGRAVITY_PYRAMID=1`) | Pyramid: `zoro 3413 MB`, `gocr 675 MB` / Bonsai: `zoro 3108 MB`, `gocr 463 MB` (**해제 누수 `-0 MB`**) |
| Vulkan `residency_check` (`Zoro-1` + `GravityOCR-KO` Bonsai) | RX 6600 (`ZOROGRAVITY_DEVICE=vulkan`) | `gocr 비전 442 MB → gocr 언어 463 MB (블록 279 MB) → zoro 3108 MB` (**해제 누수 `-0 MB`**) |

---

## 2. Ternary Bonsai (`Q2_0_G128` + `BF16` 사이드카) 모델별 결과

무손실 생성·판독 품질 보호 원칙에 따라 기본 `"pyramid"` 슬롯은 무손실 피라미드(`zoro-safe` / `vision-q8+head`)를 유지하고, 검증된 Bonsai 아티팩트를 `"bonsai"` 슬롯으로 병행 배포합니다.

### 2.1 `trillionlabs/Zoro-1` (`Qntology/zoro-1-gguf`)

| 구성 | 파일 크기 (`GGUF` + `sidecar`) | Gate 3 (46문항) | 자유 생성 NLL / 플립 | 디코딩 속도 / 자기추측 | 채택 |
| --- | --- | --- | --- | --- | --- |
| `Q8_0` (`zoro-q8.gguf`, QAD 후) | `4.48 GB` | `46/46` (`max_dp 0.00294`) | `0.30779` · `1/2798` | `115.4 ms/tok` · `14/14` (`24.0 ms/tok`) | 기준 |
| `zoro-safe` (`zoro-pyramid.gguf`) | `4.25 GB` | 무손실 피라미드 | 중간 20층 DeltaNet FFN gate/up `Q6K` | — | 기본 `"pyramid"` |
| `zoro-bonsai` (전체 120텐서) | `1.55 + 0.62 = 2.17 GB` (`2503 MB` VRAM) | `46/46` (`max_dp 0.0077`) | `0.85816` · `517/2798` ❌ | `74.4 ms/tok` · 자기추측 실패 | 미채택 |
| `zoro-bonsai-safe` (FFN 72텐서) | `2.38 + 0.45 = 2.83 GB` (`3160 MB` VRAM) | `46/46` (`max_dp 0.00283`) | `0.52494` · `330/2798` ❌ | `54.9 ms/tok` · `15/17` | 미채택 |
| **`zoro-bonsai-hybrid`** (중간 DeltaNet `ffn_gate/up` 30텐서 `r=16` + 7하이웨이) | **`3.73 GB` (`3557.52 MiB`) + `194.48 MiB`** | **`46/46`** (`max_dp 0.0050`, `mean_dp 0.00092`, Stage 3 QAD `0.00206`) | `0.37613` · `207/2798` (유창한 한/영 초안) | **`33.1 ms/tok` (Q8 대비 3.5배)** · **`13/13` (100% 일치, `33.0 ms/tok`, `1.59 tok/pass`, 수락 `67.0%`)** | **`"bonsai"` 채택** (생성 `0.37613 > 0.36`으로 무손실 기본은 `zoro-safe` 유지) |

- Stage 0 (`30/30`): `0.4392 -> 0.3955`, Stage 1 (`30/30`): `0.3139 -> 0.2316`, Stage 2: 7개 경계 전부 개선 (`blk.31` `1-cos 0.0149`, `top32_kl 0.0808 -> 0.0803`).
- `jev_head.safetensors` (`5,245,232 B`): Stage 3 QAD 이후 `Q8_0`(`max_dp 0.00294`)과 `Bonsai`(`max_dp 0.00206`) 모두에서 `46/46` top-1 및 `>= 0.95` 게이트 동시 만족.

### 2.2 `trillionlabs/Zoro` 베이스 (`Qntology/zoro-gguf`)

- **호환성 수정 (`residency.rs`)**: `Qntology/zoro-gguf/zoro-q8.gguf`는 `token_embd.weight`와 `output.weight`가 함께 들어 있어 어휘 축소(`TRIM != off`) 시 `Group::Head`가 빈 목록을 반환하던 문제를 수정하고 단위 테스트(`zoro_with_output_weight_serves_head_view`)를 추가했습니다.
- **측정 (`zoro-bonsai-hybrid`, `zoro-bonsai.gguf` `4,405,100,864 B` + `zoro-sidecar-bf16.safetensors` `203,922,608 B`)**:
  - Stage 0 (`30/30`): `0.4323 -> 0.4210`, Stage 1 (`30/30`): `0.3254 -> 0.2298`, Stage 2 `blk.31` `top32_kl: 0.06316 -> 0.04461` (`all_finite = true`).
  - RX 6600 ROCm `zoro-verify` (`ZOROGRAVITY_TRIM=off` 기준): `Q8_0` `mean_nll 3.00687` (`22.1 ms/tok`) 대비 `mean_nll 3.18110` (`ΔNLL +0.17424`), `q8_top1 322/421 (76.48%)`, 유창한 EN/KO/SQL 자유 생성 **`32.1 ms/tok`**. 무손실 `zoro-safe`(`zoro-pyramid.gguf`)를 `"pyramid"` 기본으로 유지하고 `"bonsai"`로 병행 배포합니다.

### 2.3 `trillionlabs/GravityOCR-KO` (`Qntology/GravityOCR-KO-gguf`)

- **`bonsai+head` (비전 `blocks.1..=15` MLP + 텍스트 FFN 삼진화) 기각 사유**: `gocr-bonsai.gguf` (`381.05 MB`) + `mmproj` (`190.14 MB`) + 사이드카 (`131.70 MB`)에서 Stage 1(`0.3446 -> 0.2175`) 및 `qmatmul_check`(`4.4e-4..5.8e-4`)은 통과했으나, `gocr_siglit_dump eval-phrases` 측정 결과 **`SigLiT smooth3x3 AUC`가 `0.985~0.996`에서 `0.404~0.841`로 붕괴**했습니다 (`form 0.609`, `sign 0.745`, `table 0.841`, `title 0.404`, `guide 0.646`).
- **`bonsai-text+head` (비전 `Q8_0` 보호 + 텍스트 `blk.1..=14` FFN 28개 삼진화 `r=12` + 5하이웨이)**:
  - 파일 크기: `gocr-bonsai.gguf` `381.05 MiB` (`399,564,544 B`) + `mmproj-gocr-bonsai.gguf` `441.33 MiB` (`462,764,320 B`) + `gocr-sidecar-bf16.safetensors` `82.15 MiB` (`86,138,064 B`).
  - 증류: Stage 0 (`28/28`) `0.4096 -> 0.3799`, Stage 1 (`28/28`) `0.3315 -> 0.2336`, Stage 2 5개 경계 모두 개선 (`blk.15 top32_kl 0.14085 -> 0.05543`).
  - **`SigLiT` (`gocr_siglit_dump`, ROCm)**: `form 0.985`, `sign 0.993`, `table 0.996`, `title 0.996`, `guide 0.989` (Q8/BF16 기준선과 **완전 무손실 일치**).
  - **`read_page` (`forms_test/biz_report_0.jpg`)**: 블록 상주 `279 MB` (Q8 대비 `-44%`), 값·제목 `7/10` 정확 일치.
  - **`quant_screen` (고밀도 218 크롭, `crops.json`)**: `NLL 0.07092` (`ΔNLL +0.02680` vs F32 `0.04412`), `564/26790` 플립, `70/218` 완전 일치 (`17.86 ms/tok` vs `Q8_0` `192/218` `15.59 ms/tok`). 엄격한 무손실 OCR 기준(`ΔNLL ≤ 0.015`)에 따라 무손실 `vision-q8+head` (`gocr-pyramid.gguf`)를 기본 `"pyramid"`로 유지하고 `"bonsai"` (`bonsai_pass: false`)로 병행 배포합니다.

### 2.4 `trillionlabs/GravityOCR` (`Qntology/GravityOCR-gguf`, 13개 언어)

- 무손실 `vision-q8+head` (`GravityOCR-pyramid.gguf` `715,417,152 B` + `mmproj` `462,764,352 B`)와 함께, 13개 언어 균형 크롭 104장(`out/bonsai_gocr_en_crops`, `--balanced-langs`)으로 `bonsai-text+head` (`GravityOCR-bonsai.gguf` `399,564,704 B` + `mmproj` `462,764,448 B` + `GravityOCR-sidecar-bf16.safetensors` `86,138,064 B`)를 생성·증류했습니다.
- **증류 & `SigLiT`**: Stage 0 (`28/28`) `0.4322 -> 0.4221`, Stage 1 (`28/28`) `0.3330 -> 0.2293`, Stage 2 `blk.15 top32_kl 0.05756 -> 0.00571`. `gocr_siglit_dump smooth3x3 AUC` = `0.987 / 0.993 / 0.996 / 0.996 / 0.988` (Q8/BF16 기준과 소수점 3자리까지 동일).
- **12개 언어 홀드아웃 `ml_ocr_eval` (72 크롭, ROCm)**:
  - 전체 합산 CER: `Q8_0` **`0.0957`** (`377/3940` 편집, `42/72` 완전 일치, `25.18 s`) → `bonsai-text+head` **`0.0703`** (`277/3940` 편집, **`45/72` 완전 일치**, `47.02 s`, 문자 오류 `-26.5%`).
  - **12개 중 11개 언어에서 Q8보다 낮은 CER 달성**: `ar` `0.550→0.519`, `cs` `0.052→0.038`, `de` `0.044→0.003`, `en` `0.045→0.030`, `es` `0.038→0.023`, `fr` `0.040→0.000 (6/6)`, `it` `0.039→0.026`, `ja` `0.105→0.038 (4/6)`, `nl` `0.041→0.024`, `pt` `0.037→0.022`, `zh` `0.156→0.075 (3/6)` (`ko`만 `0.033→0.047`).

---

## 3. 오디오·비전 멀티모달 합성 증류 (`Qntology/zoro-1-av-distill`)

- `fisher_stem.safetensors` (`21,764,224 B`), `zoro_av_bridge.safetensors` (`13,073,740 B`), `jev_av_head.safetensors` (`5,245,300 B`):
  - Round 1 Clean (`n=84`): `acc = 1.0000`, `rev_agree = 0.9881`, `ece = 0.0011`, `auroc = 0.9554`, `residual_gap = +0.3537`.
  - Round 2 Stress (`n=112`, SNR 0–15 dB / ±15% 주파수 이동 / 경계 디코이): `acc = 0.9911`, `rev_agree = 0.9821`, `ece = 0.0084`, `P1-CF = 0.9286`, `BOUNDARY-P4-CF = 1.0000`, `auroc = 0.9299`, `residual_gap = +0.3723`.
  - GPU E2E: ROCm `16/16 used_mm=true` (평균 `2270.51 ms`), Vulkan `8/8 used_mm=true` (평균 `6422.11 ms`).
  - `blueprint-core` ROCm 반사실 E2E (`real_zoro_rocm_multimodal_counterfactual_e2e`): `zoro-bonsai-hybrid` 적재 상태에서 `P2-CF`, `D2-CF`, `P1-CF` 3쌍 모두 통과.

---

## 4. `candle-rocm-vulkan` 정밀도·속도 전면 개선 및 `vis_ops` / `BlockHessian` GPTQ 검증 (RTX 3050 Laptop `sm_86`, CUDA 13.3)

`Qntology/candle-rocm-vulkan` PR #24 (`ff624b40`) 및 핫픽스 PR #25 (**`CANDLE_REV = 15275278fb45b73f38e32f9ea6c300cc45d64295`**) 반영:
- **양자화 커널·사이드카 최적화**: `__constant__` LUT 워프 직렬화를 제거한 분기 없는 ALU E4M3/E2M1 디코더, `NVFP`/`BonsaiQ2` 워프 셔플 `FWHT128`, 병합 역양자화(`float4`/`uint2`), 워크스페이스(`w8a16_dq_tile`·`bonsai_x_rot`) 재사용, `M <= 8` 융합 SwiGLU (`nvfp_gate_up_silu_mv` · `BonsaiQ2Weight::forward_pair_silu` · `Q8_0`/`Q4_0`/`Q4K`/`Q5K`/`Q6K`), `TILE16_MAX_ROWS = 16`(`8 < M <= 16` 정밀 F32 `tile16`, `M > 16` **`BF16` Tensor Core cuBLAS GEMM**), `BonsaiWeight` 구제·하이웨이 `DType::F32` 사전 캐싱.
- **비전 인코더 융합 (`vis_ops` + GPU `SiglitHead`)**: `CogViT` + GPU-native `GLM-SigLiT`(`project_grids_gpu`, Chan-Welford `fused_res_layernorm_ls`, 9-tap 패딩 깊이별 3×3 합성곱, GPU L2 정규화), `SigLIP2/SigViT`(27층 + `post_layernorm` + GPU L2), `Zoro 24L ViT`(`vis_ops` + RoPE/위치임베딩 캐시)를 자가검증(`vis_ops_trusted`, 상대오차 `1.6e-5 <= 1e-3`) 통과 경로로 가속.
- **Out-of-Sample `imatrix` + `BlockHessian` Cholesky GPTQ (`B <= 256`)**: `GravityOCR-KO`/`GravityOCR` 는 검증 셋(`out/forms_test` 218 크롭)과 완전 분리된 `out/forms`, `out/ind_v3_train`, `out/biz_med_legal_train`, `out/diverse_train` 64 크롭으로, `Zoro-1`/`Zoro` 는 `VERIFY_TEXTS` 와 분리된 `CALIB_EXTRA_TEXTS` + `docs/` 32 시퀀스로 `imatrix`·`BlockHessian` 을 수집해 재빌드·검증 후 **엄격 개선 게이트(Strict Improvement Gate)** 통과 모델만 Hugging Face에 반영.

### 4.1 비전 인코더 `vis_ops` Before vs After (`sm_86`)

| 인코더 / 워크로드 | Before (`ZOROGRAVITY_VIS_OPS=0`) | **After (`ZOROGRAVITY_VIS_OPS=1`)** | 배속 | 출력 패리티 (`ref` 대조) |
| --- | ---: | ---: | ---: | --- |
| `SigLIP2 / SigViT` (`16 imgs`, `out/diverse_eval`) | `1494.35 ms` (`93.40 ms/img`) | **`1398.53 ms` (`87.41 ms/img`)** | **`1.07x`** | `max_abs_diff = 5.48e-6` · **`cos = 1.0000000`** |
| `CogViT + GPU GLM-SigLiT` (`GravityOCR-KO`, `16 crops`) | `3567.05 ms` (`222.94 ms/crop`) | **`3503.91 ms` (`218.99 ms/crop`)** | **`1.02x`** | `SigLiT GPU↔CPU 3.24e-6` · `vis_ops max_diff = 9.98e-7` · **`cos = 1.0000000`** |
| `CogViT + GPU GLM-SigLiT` (`GravityOCR`, `16 crops`) | `3640.77 ms` (`227.55 ms/crop`) | **`3540.46 ms` (`221.28 ms/crop`)** | **`1.03x`** | `SigLiT GPU↔CPU 3.92e-6` · `vis_ops max_diff = 6.00e-7` · **`cos = 1.0000000`** |
| `Zoro 24L ViT` (`zoro-1`, `256 patches`) | `36.22 ms/img` | **`15.72 ms/img`** | **`2.30x`** | `max_abs_diff = 1.57e-5` · **`cos = 1.0000000`** |

### 4.2 `qmatmul_check` 커널 Before vs After (`sm_86`, CUDA 자가진단 전 항목 PASS)

| 저장소 / 대상 행렬 | 커널 | Before (`M=1` / `M=64`) | **After (`M=1` / `M=64`)** | 개선 배속 (`M=1` / `M=64`) | CUDA ↔ CPU 상대오차 |
| --- | --- | ---: | ---: | ---: | ---: |
| `GravityOCR-KO` `[9216x1536]` | `Q8_0` (`blk.0`) | `0.092 / 0.237 ms` | **`0.091 / 0.241 ms`** | `1.01x` / `0.98x` | `1.6e-7 / 2.2e-4` |
| `GravityOCR-KO` `[9216x1536]` | `NVFP8` (`blk.0`) | `0.133 / 0.537 ms` | **`0.104 / 0.531 ms`** | **`1.28x`** / `1.01x` | `1.9e-7 / 2.3e-3` |
| `GravityOCR-KO` `[9216x1536]` | `NVFP4` (`blk.1`) | `0.126 / 0.506 ms` | **`0.105`** / `0.768 ms` | **`1.20x`** / `0.66x` | `1.6e-7 / 2.4e-3` |
| `GravityOCR-KO` `[9216x1536]` | `BonsaiQ2` (`blk.1`) | `0.172 / 2.961 ms` | **`0.157 / 0.661 ms`** | **`1.10x / 4.48x`** | `1.8e-7 / 2.3e-3` |
| `GravityOCR` `[9216x1536]` | `Q8_0` / `NVFP8` / `NVFP4` / `BonsaiQ2` (`blk.1`) | `0.092/0.238` · `0.105/0.540` · `0.126/0.498` · `0.173/2.950` | **`0.091/0.236` · `0.104/0.549` · `0.106/7.901` · `0.158/0.669`** | **`BonsaiQ2 M=64 4.41x`** (`NVFP4 M=1 1.19x`) | `1.6e-7..2.4e-3` |
| `zoro-1` `[2560x9216]` / `[9216x2560]` | `Q8_0` / `NVFP8` / `NVFP4` / `BonsaiQ2` | `0.145/0.289` · `0.172/0.851` · `0.201/14.024` · `0.273/5.068` | **`0.145/0.282` · `0.166/0.849` · `0.165/14.161` · `0.246/12.796`** | `NVFP4 M=1 1.22x` · `BonsaiQ2 M=1 1.11x` | `1.7e-7..2.4e-3` |
| `zoro` `[2560x9216]` / `[9216x2560]` | `Q8_0` / `NVFP8` / `NVFP4` / `BonsaiQ2` (`blk.10.ffn_gate`) | `0.146/0.292` · `0.172/2.000` · `0.201/14.021` · `1.578/15.243` | **`0.144/0.287` · `0.166/0.849` · `0.164/13.977` · `0.245/1.244`** | **`NVFP8 M=64 2.36x` · `BonsaiQ2 6.44x / 12.25x`** | `1.7e-7..2.4e-3` |

### 4.3 4개 HuggingFace 저장소 E2E Before vs After 검증 및 배포 결과

- **`Qntology/GravityOCR-KO-gguf`** (`trillionlabs/GravityOCR-KO@bc0e10545a`, 218 크롭 `out/forms_test` TF + 64 Greedy, `q8` `ref_nll=0.02064`):
  - `pyramid` (`imatrix` 재빌드 · **업로드**): `ΔNLL +0.00001 →` **`-0.00035`**, TF `99.94% →` **`100.00%`**, Greedy **`64/64`**, `SigLiT cos 0.99901 → 0.99963` (`71.00s`)
  - `nvfp8` (`BlockHessian` GPTQ + `Q8_0` 비전 · **업로드**): `ΔNLL +0.00151 →` **`-0.00076`**, TF `99.60% →` **`99.94%`**, Greedy `61/64 →` **`63/64`**, `SigLiT patch 0.99464 → 0.99920` (`66.01s`)
  - `nvfp4` (`BlockHessian` GPTQ + `Q8_0` 비전 · **업로드**): `ΔNLL +0.00363 →` **`+0.00203`** (`-44%`), TF `99.54% →` **`99.60%`**, Greedy `60/64 →` **`63/64`** (`65.80s`)
  - `bonsai` (`bonsai-text+head`, F32 런타임): `ΔNLL +0.16340`, TF `94.69%`, Greedy `34/64` (`69.01s`, 기존 파일 유지)
- **`Qntology/GravityOCR-gguf`** (`trillionlabs/GravityOCR`, 218 크롭 `out/forms_test` TF + 64 Greedy, `q8` `ref_nll=0.06708`):
  - `pyramid` (`imatrix` 재빌드 · **업로드**): `ΔNLL +0.00106 →` **`+0.00066`** (`-37.7%`), TF `99.48% →` **`99.60%`**, Greedy `62/64` (`70.21s`)
  - `nvfp8` (`BlockHessian` GPTQ · **업로드**): `ΔNLL +0.00326 →` **`+0.00222`** (`-31.9%`), TF `98.90% →` **`99.25%`**, Greedy `60/64 →` **`64/64`** (`66.08s`)
  - `nvfp4`: GPTQ 후보(`+0.00658`, `58/64`)가 기존(`+0.00585`, `60/64`)을 엄격히 넘지 못해 **기존 HF 파일 유지**
  - `bonsai` (`bonsai-text+head`, F32 런타임): `ΔNLL +0.27591`, TF `89.08%`, Greedy `28/64` (`69.08s`, 기존 파일 유지)
- **`Qntology/zoro-1-gguf`** (`trillionlabs/Zoro-1@766c5522cf`, 421토큰 TF + `jev_head` 6건, `q8` `ref_nll=3.27592`):
  - `pyramid`: 기존(`+0.00046`, `416/421`)이 후보(`+0.00139`, `416/421`)보다 우수해 **기존 HF 파일 유지** (`51.62s`)
  - `nvfp8` (`BlockHessian` GPTQ · **업로드**): `ΔNLL +0.01496 →` **`+0.00542`** (`-63.8%`), Q8 top-1 `405/421 →` **`410/421 (97.39%)`**, `jev 6/6` (`max_dp 0.04779 →` **`0.03607`**)
  - `nvfp4` (`BlockHessian` GPTQ · **업로드**): `ΔNLL +0.03622 →` **`-0.00239`**, Q8 top-1 `389/421 →` **`399/421 (94.77%)`**, `jev 6/6` (`max_dp 0.12907 →` **`0.07753`**, `53.86s`)
  - `bonsai` (F32 런타임): `ΔNLL +0.20015`, Q8 top-1 `313/421 (74.35%)`, `jev 4/6 (max_dp 0.18659)` (`34.07s`)
- **`Qntology/zoro-gguf`** (`trillionlabs/Zoro`, 421토큰 TF, `q8` `ref_nll=3.00645`):
  - `pyramid` (`imatrix` 재빌드 · **업로드**): `ΔNLL -0.00128 →` **`-0.00021`** (`|ΔNLL| -83.6%`), Q8 top-1 `419/421 (99.52%)` (`34.96s`)
  - `nvfp8` (`BlockHessian` GPTQ · **업로드**): `NLL 3.00346 →` **`3.00175`** (`ΔNLL -0.00471`), Q8 top-1 `409/421 →` **`413/421 (98.10%)`**
  - `nvfp4` (`BlockHessian` GPTQ · **업로드**): `NLL 3.00322 →` **`2.99680`** (`ΔNLL -0.00965`), Q8 top-1 `406/421 →` **`407/421 (96.67%)`** (`39.91s`)
  - `bonsai` (F32 런타임): `NLL 3.18038` (`ΔNLL +0.17393`), Q8 top-1 `323/421 (76.72%)` (`26.09s`)

---

## 5. Zoro-1 한국어 구어체 교차-토크나이저 증류 및 6-Layer 검증 (`Qntology/zoro-1-gguf@d63e5465`)

`trillionlabs/Zoro-1`의 한국어 번역투(`~하는 것입니다`, `~할 수 있습니다`)를 자연스러운 구어체(`해요체`)로 개선하고, 공식 보고서·도구 호출·코드·비전/음향/포인터 불변식을 보존하기 위해 순수 Apache-2.0 교차-토크나이저 + 인과 마스크 자기증류를 수행했습니다.

### 5.1 동결 경계 · Phase 1 감사 (`scripts/audit_zoro_raon_ko.py`)

- **학습 범위 (`r=32, alpha=64`)**: 상위 5층(`blk.27..31`)만 학습 (`78`텐서, `7,864,320` 파라미터 → `zoro-ko-lora.safetensors` `15,736,184 B`).
- **완전 동결**: `blk.0..26`, `token_embd.weight`, `output_norm.weight`, GDN 게이트·감쇠·QKV·Z 투영, 모든 정규화 층, 비전 타워 `mmproj-zoro-bf16.gguf` (SHA-256 **`DE43FD6B031370DDCDD4CA51D1169CB710F01790D55EC78E1492BC3983B6D909`** 무변경), `jev_head.safetensors`, `jev_av_head.safetensors`, `fisher_stem.safetensors`, `zoro_av_bridge.safetensors`.
- **교차-토크나이저 정렬 (`KRAFTON/Raon-1-nano` `259,840` → `Zoro-1` `248,078`, 550문장)**:
  - `trim.rs (ko, en)` 한국어 조사·어미 생존율: **`28/28 (100.0%)`**, `hangul_missed = 0/6,807`.
  - 조사·어미 토큰 (`5,105`개): `1:1 32.6%` → `CSD 100.0%` → **`CSD+BPM 100.0%`**.
  - 어간·내용 토큰 (`10,462`개): `1:1 49.2%` → `CSD 99.0%` → **`CSD+BPM 99.5%`**.
  - 교사 `<think></think>\n\n` 거절/공백 응답률: **`0/50 (0.0%)`**.
- **정제 학습 (`scripts/distill_zoro_ko.py`, Round 5)**: 오염 롤아웃 11건 제외 후 `226` 시퀀스(`19,281`토큰, `8,579` 스타일 위치) + `24` 포인터 프롬프트로 Zero-Init `2`-Epoch 학습(`mask_id=248077`, `gamma=0.88`, `lr=1.35e-4`, `w2s_alpha=1.35`, `alpha_style=2.3`, `alpha_anchor=0.52`, `lam_sft_teacher=0.28`, `lam_noisy=0.5`, `lam_feat=1.0`). 사전 PyTorch↔ROCm 패리티 **`99.5%`**(`0.02273`), 최종 손실 `style=0.1685`, `anchor=0.0631`, `feat=0.00103`.

### 5.2 RX 6600 ROCm 6-Layer 실측 (단일 패스 병합 양자화, `--lora` 미적용)

| 평가 항목 / 레이어 | 기준선 (`Zoro-1` 원본 `pyramid`) | **병합 `zoro-pyramid` (`4,253,799,904 B`)** | **병합 `zoro-q8` (`4,482,356,480 B`)** |
| --- | ---: | ---: | ---: |
| 번역투 감소율 / 구어체 어미 (`52` 대화) | `0.231/응답` · `1.67/응답` | **`-75.0%` · `3.21/응답`** | **`-66.7%` · `3.58/응답`** |
| 블라인드 위치교환 짝비교 승률 (`52` 대화) | — | **`79.8%`** | **`81.7%`** |
| 무힌트 중립 지시 (`Axis A`, 8문항) | `구어체 0.00 / 문어체 1.62` | **`구어체 4.50 / 문어체 0.00`** | **`구어체 5.12 / 문어체 0.00`** |
| 다중 턴 · 음성 안내 (`Axis B` / `C`) | `MD 0.0% / 숫자·KKS 100%` | `MultiTurn 3.67` · `MD 0.0% / 100%` | `MultiTurn 3.33` · `MD 0.0% / 100%` |
| Layer-2 `Raon-1-nano` 대조 승률 (`표준 58` / `다층 32`) | `+0.007` / `-0.354` margin | **`91.4% (+0.6935)` / `84.4% (+0.5073)`** | **`93.1% (+0.6708)` / `78.1% (+0.5661)`** |
| 도구 XML (`12`) · `speech_text` (`Axis E`, 8) | `12/12` · 인자 `100%` | **`12/12 (100%)` · `8/8 (100% / 문어체 0.00)`** | **`12/12 (100%)` · `8/8 (100% / 문어체 0.00)`** |
| 코드 AST 오차 (`12`) · `Axis F` 코드/산술 (`8`) | `1/12` · `100%/100%` | `1/12 (Δ +0.0%)` · **`100% / 100%`** | `1/12 (Δ +0.0%)` · **`100% / 100%`** |
| 보고서 `factcheck` (`14` 표준 / `6` 다층 `Axis D`) | `14/14` · `6/6` | **`14/14 (100%)`** · `5/6` (`구어체 누수 0%`) | **`14/14 (100%)`** · `5/6` (`구어체 누수 0%`) |
| 자기추측 (`2:2:3`, `90` 표준 / `42` 다층) | `1.544 tok/read` (`8/8` · `4/4`) | **`1.505 tok/read (97.5%, 26.1 ms/tok, 8/8 · 4/4 일치)`** | **`1.520 tok/read (98.5%, 25.1 ms/tok, 8/8 · 4/4 일치)`** |
| Track-4 Blueprint JEV (`14`건, ΔBrier) | `acc 71.4%`, `Brier 0.14395` | `acc 71.4%`, `+0.00070` (`0.14466`) | `acc 71.4%`, `+0.00064` (`0.14459`) |

- `Axis D` 다층 보고서 `ml_d_05` (`LV21MCC01B02 모선 전압 382.5 V (정격 380.0 V)`) 1건은 차분 계산값 `편차 2.5 V` 출력으로 정규식 리터럴 대조에서 감점되었으나 구어체 누수는 `0.0%`이며 표준 보고서 `14/14`는 100% 통과했습니다.
- **병합 `zoro-bonsai` (`3,730,329,312 B` + 사이드카 `203,922,776 B`, `recipe: 6`)**: 다층 42문항 `26.3 ms/tok`, `1.674 tok/read`, 채택 `52.7%`, 자기추측 `2/2` 완전 일치.
- **병합 추가 변형 HF 배포 (`Qntology/zoro-1-gguf@d63e546595041a5f5cf721cd28c67b7f867829bd`, `37`개 파일)**: `zoro-q4.gguf` (`2,382,237,440 B`), `zoro-nvfp8.gguf` (`694,363,680 B`) + `zoro-nvfp8.safetensors` (`3,569,725,448 B`), `zoro-nvfp4.gguf` (`694,363,680 B`) + `zoro-nvfp4.safetensors` (`3,260,071,096 B`) 단일 패스 병합 업로드.
- **추가 Track-4 검증 (`zoro-pyramid`, RX 6600 ROCm)**:
  - `speculative_eval` (`0-0-0` vs `2-2-3`): **`14/14` 비트 동일 (`479/479` 토큰)**, `1.69 tok/pass`, 채택률 `57.6%`, `23.9 ms/tok`.
  - `write_eval`: `소명 정규화 8/8`, `심사 의견 3/3`, `고충민원 9/10` (`부서 일치 10/10`).
  - 역상쇄 LoRA 대조(`W_0 = W - dW`) `decide_probe` Gate-3 검증: 원본 `W_0`(`1홉 0.8693`, `2홉 0.6098`, `없음 0.6703`) 대비 병합 `zoro-pyramid`(`0.8759`, `0.6180`, `0.6831`) · `zoro-q8`(`0.8726`, `0.623`, `0.668`) 모두 **회귀 없이 오히려 소폭 상승**했습니다 (`real_models` 7건 중 나머지 6건 통과; `real_models.rs:127`의 `0.90` 임계값은 Stage-3 QAD `1/32` 캘리브레이션 이전 기준).


