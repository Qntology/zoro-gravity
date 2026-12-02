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

## 4. `candle-rocm-vulkan` 통합 · CUDA 2-패스 `layer_norm` · NVIDIA `nvfp8`/`nvfp4` (RTX 3050 Laptop `sm_86`, CUDA 13.3)

`Qntology/candle-rocm-vulkan` PR #22(`importance` · `nvfp` · `bonsai` 커널 통합) 및 PR #23(`CANDLE_REV = f4958dfc2714b3a9d25cb503c868e115bd747aad`) 반영 기준:
- **CUDA `layer_norm` 2-패스 중심 분산 수정 (`layernorm_2p`)**: `+1000.0` DC 오프셋 스트레스에서 소거 오차를 제거해 RTX 3050 자가진단 상대오차 **`5.2e-8 <= 1e-3` (PASS)** 확인(기존 CPU 폴백 해제).
- **CUDA `M > 8` 프리필 Tensor Core GEMM 가속 (`W8A16` / `W4A16`)**: `NVFP8`, `NVFP4`, `BonsaiQ2` 는 `M = 1..8` 디코드 시 전용 CUDA 역양자화-내적 커널, `M > 8` 프리필 시 **`BF16` (`sm_80+`, `CUDA_R_16BF`) / `F16` (`sm_75`) Tensor Core cuBLAS (`CUBLAS_COMPUTE_32F`)** 로 실행됩니다 (네이티브 `W8A8`/`W4A4` Tensor Core MMA 미사용).
- **기본 로더 (`load_active_on`)**: 무손실 `pyramid` 기본값 유지, `ZOROGRAVITY_NV_TIER=nvfp8|nvfp4` 명시적 옵트인(`ada`/`hopper` → `nvfp8`, `blackwell` → `nvfp4`), CogViT 비전 타워 `Q8_0` 보호.

### 4.1 `qmatmul_check` (`sm_86`, `layer_norm 5.2e-8 <= 1e-3` PASS)

| 저장소 / 대상 행렬 | 커널 (`M=1` / `M=64`) | CUDA ↔ CPU 상대오차 | CUDA 지연 |
| --- | --- | ---: | ---: |
| `GravityOCR-KO` (`blk.*.ffn_gate_up` `[9216x1536]`) | `Q8_0` / `NVFP8` / `NVFP4` / `BonsaiQ2` (`blk.1`) | 모두 `<= 1e-2` PASS | `Q8_0` `0.092 / 0.237 ms` · `NVFP8` `0.133 / 0.537 ms` · `NVFP4` `0.126 / 0.506 ms` · `BonsaiQ2` `0.172 / 2.961 ms` |
| `GravityOCR` (`blk.*.ffn_gate_up` `[9216x1536]`) | `Q8_0` / `NVFP8` / `NVFP4` / `BonsaiQ2` (`blk.1`) | `1.6e-7..2.4e-3 <= 1e-2` | `Q8_0` `0.092 / 0.238 ms` · `NVFP8` `0.105 / 0.540 ms` · `NVFP4` `0.126 / 0.498 ms` · `BonsaiQ2` `0.173 / 2.950 ms` |
| `zoro-1` (`blk.0.ffn_down` `[2560x9216]`, `blk.10.ffn_gate` `[9216x2560]`) | `Q8_0` / `NVFP8` / `NVFP4` / `BonsaiQ2` | `1.9e-7..2.4e-3 <= 1e-2` | `Q8_0` `0.145 / 0.289 ms` · `NVFP8` `0.172 / 0.851 ms` · `NVFP4` `0.201 / 1.111 ms` · `BonsaiQ2` `0.273 / 5.068 ms` |
| `zoro` (`blk.0.ffn_down` `[2560x9216]`, `blk.10.ffn_gate` `[9216x2560]`) | `Q8_0` / `NVFP8` / `NVFP4` / `BonsaiQ2` | `2.0e-7..2.4e-3 <= 1e-2` | `Q8_0` `0.146 / 0.292 ms` · `NVFP8` `0.172 / 2.000 ms` · `NVFP4` `0.201 / 14.021 ms` · `BonsaiQ2` `1.578 / 15.243 ms` |

### 4.2 모델별 종단간 CUDA 검증 요약 (4개 HuggingFace 저장소)

- **`Qntology/GravityOCR-KO-gguf`** (`trillionlabs/GravityOCR-KO@bc0e10545a` `4142dde2` 통일, `siglit_head.safetensors` V4.0 `70a5468b`, `q8` `ref_nll=0.04642`, 218크롭 TF + 64크롭 Greedy):
  - `pyramid` (`582.20 MiB`): `ΔNLL +0.00037`, TF `99.78%`, Greedy `63/64`, `SigLiT min=0.99726 / patch=0.99905`
  - `nvfp8` (`561.52 MiB`): `ΔNLL +0.00275`, TF `99.23%`, Greedy `61/64`
  - `nvfp4` (`437.49 MiB`, `ffn_gate_up|ffn_down`): `ΔNLL +0.00935`, TF `98.84%`, Greedy `60/64`
  - `bonsai` (`377.51 MiB`): `ΔNLL +0.22765`, Greedy `43/64`
- **`Qntology/GravityOCR-gguf`** (`trillionlabs/GravityOCR`, `q8` `ref_nll=0.09853`, 218크롭 다국어 TF + 64크롭 Greedy, CogViT 비전 `Q8_0` 보호):
  - `pyramid` (`589.77 MiB`): `ΔNLL +0.00065`, TF `99.45%`, Greedy `59/64`, `SigLiT min=0.99377 / patch=0.99865`
  - `nvfp8` (`561.52 MiB`): `ΔNLL +0.00341`, TF `98.90%`, Greedy `56/64`
  - `nvfp4` (`437.49 MiB`): `ΔNLL +0.01199`, TF `97.79%`, Greedy `52/64`
  - `bonsai` (`377.51 MiB`): `ΔNLL +0.42798`, TF `86.75%`, Greedy `36/64`
- **`Qntology/zoro-1-gguf`** (`trillionlabs/Zoro-1@766c5522cf` 통일, `q8` `ref_nll=3.27592`, 421토큰 TF + `jev_head` 6건, 4 GB VRAM 상 Greedy `vram_budget_skip`):
  - `pyramid`: `NLL 3.27638` (`ΔNLL +0.00046`), Q8 top-1 `416/421 (98.81%)`, `jev 6/6 (max_dp 0.01079)`
  - `nvfp8`: `NLL 3.29087` (`ΔNLL +0.01496`), Q8 top-1 `405/421 (96.20%)`, `jev 6/6 (max_dp 0.04779)`
  - `nvfp4`: `NLL 3.31214` (`ΔNLL +0.03622`), Q8 top-1 `389/421 (92.40%)`, `jev 6/6 (max_dp 0.12907)`
  - `bonsai`: `NLL 3.47606` (`ΔNLL +0.20014`), Q8 top-1 `313/421 (74.35%)`, `jev 4/6 (max_dp 0.18659)`
- **`Qntology/zoro-gguf`** (`trillionlabs/Zoro`, `q8` `ref_nll=3.00645`, 421토큰 TF, 4 GB VRAM 상 Greedy `vram_budget_skip`):
  - `pyramid`: `NLL 3.00518` (`ΔNLL -0.00128`), Q8 top-1 `419/421 (99.52%)`
  - `nvfp8`: `NLL 3.00346` (`ΔNLL -0.00300`), Q8 top-1 `409/421 (97.15%)`
  - `nvfp4`: `NLL 3.00322` (`ΔNLL -0.00324`), Q8 top-1 `406/421 (96.44%)`
  - `bonsai`: `NLL 3.18037` (`ΔNLL +0.17392`), Q8 top-1 `323/421 (76.72%)`

