# mmcad (한국어 안내)

> **Language:** [English](README.md) · **한국어**

**AI 에이전트, 파라메트릭 CAD 워크플로, 3D 프린팅 에셋 생성을 위한 Mediocre Maker의 초경량 Pure-Rust 헤드리스 3D 다각형 메쉬(polyhedral mesh) 모델링 엔진 (~2.1 MB 네이티브 / ~0.8 MB WASM · CLI · WASM · MCP 서버).**

`Mediocre-Maker/mmcad`는 헤드리스 Blender(`bpy`) 기반의 무거운 모델링·불린·프리뷰 파이프라인을 단일 Pure-Rust 바이너리로 대체하여, 선언적 파이프 언어(`Forma-Pipe`), 시맨틱 엣지/면 셀렉터, `--strict` 다양체(manifold) 검증, 트랜잭션 스냅샷, 제로 GPU 4-뷰 스튜디오 렌더러를 제공합니다.

> **1단계 호환성 참고:** 기존 `v0.4.1` 스크립트·WASM·MCP 연동과의 완전한 호환성과 안정성을 유지하기 위해 1단계에서는 내부 Rust 크레이트명(`crates/forma-*`), CLI/MCP 바이너리명(`forma`, `forma-mcp`), DSL명(`Forma-Pipe`)을 그대로 유지합니다.

---

## 두 가지 핵심 기둥 (Core Pillars)

1. **진정한 퍼미시브 오픈소스 (True Permissive Open Source):** `wrong-nebula/forma`의 마지막 MIT 커밋인 `v0.4.1` (`53bfeb4e4d`)까지만 기반으로 삼은 엄격한 **MIT 클린룸** 코드베이스이며, `Cargo.lock` 기준 **14개 외부 크레이트** 모두 퍼미시브 라이선스만 사용합니다.
2. **극한의 경량성 (Extreme Lightweightness):** Pure Rust 단일 바이너리(**~2.1 MB** 네이티브 / **~0.8 MB** WASM), **밀리초 단위** 지오메트리 연산 및 3D 프린팅 DFM 검사, 4개 툴(`eval`, `inspect`, `tx`, `export`) 기준 **~2.26 KB JSON**의 초경량 MCP 스키마를 제공합니다.

---

## 정직한 커널 스펙 · 길이 단위 내보내기 · 3D 프린팅 DFM 게이트

- **이중 정밀도 Watertight 다각형 메쉬 커널:** BVH 국소화 CSG 불린, 다중 홀 배치 처리, 강화된 `--strict` 다양체 검증, `shell`/`bevel`/`inset`, `clearance(a, b)`, `section(part, z)` 단면 분석을 제공합니다.
- **확장된 파라메트릭 `Forma-Pipe` DSL:** 렉시컬 스코프 `def` 매크로(`def name(p1, p2=default) = expr`), 리스트 컴프리헨션(`[expr for i in range(...)]`), `scene.parts` 및 `--scene` 내보내기에서 제외되는 `_` 로컬 바인딩(`_tmp = ...`), 확장 수학/삼각함수(`%`, `tan`, `atan`, `atan2`, `floor`, `ceil`, `round`, `min`, `max`, `clamp`, `pow`), 그리고 백래시·보어를 지원하는 watertight 인볼류트 평기어 `gear()` 프리미티브를 지원합니다.
- **정직한 `.step` 출력 범위:** `.step`/`.stp` 내보내기는 다각형 메쉬 기반의 **평면 패싯(faceted) ISO 10303-21 솔리드**를 생성하며, 해석적 원통(analytic cylinder)이나 NURBS B-rep 커널이 아닙니다.
- **길이 단위 보장 (`mm` 기본, `cm` / `m` / `in`):** `Forma-Pipe`의 `units(mm)` 또는 CLI `--unit` 옵션으로 물리 스케일을 일관되게 유지합니다.
  - **`.3mf`:** `<model unit="millimeter|centimeter|meter|inch">` 명시 기록
  - **`.step` / `.stp`:** ISO 10303-21 `SI_UNIT` (`mm`/`cm`/`m`) 및 `CONVERSION_BASED_UNIT('INCH', ...)` (`in`) 기록
  - **`.glb` (glTF 2.0 Y-up):** 표준에 맞춰 미터(`m`) 단위로 자동 환산 (`mm` ×0.001, `cm` ×0.01, `m` ×1.0, `in` ×0.0254) 및 선택적 `--quantize` (`KHR_mesh_quantization`) 압축 지원 (`KHR_meshopt_compression` 필수 파일 가져오기 시 명확한 진단 후 즉시 중단)
- **크로스 플랫폼 `Native == WASM` 비트 일치 수학:** 호스트 `libm`/FMA 없이 순수 Rust IEEE-754 초월함수로 네이티브와 WASM이 동일한 `.glb` SHA-256 해시를 보장합니다.
- **Pure-Rust 3D 프린팅·구조 DFM 게이트 (`check`, `lint`, `--print-check`):** 일반 `eval` 지연 `0 ms`로 지연 실행되며, watertight/비다양체(`WT`/`NM=0`/`B=0`), 빌드 베드(`--bed WxDxH`), 최소 벽 두께(`--min-wall`), 빌드 플레이트 접촉 제외 오버행 및 부양 아일랜드, 주축 단면 슬라이싱 기반 약한 목(weak-section)·응력 집중 노치(stress riser) 및 `intent("press-fit", ...)` 허용 간섭을 검사합니다.

---

## Mediocre Maker 생태계 연동

- **[`Mediocre-Maker/mmgadget`](https://github.com/Mediocre-Maker/mmgadget)** — 물리 기구·파라메트릭 CAD·공차/조립 검증 및 `.3mf`/`.stl`/`.step` 기반 3D 프린팅 워크플로
- **[`Mediocre-Maker/mmsim`](https://github.com/Mediocre-Maker/mmsim)** — `mmcad`가 생성한 `.glb` 3D 에셋을 활용하는 물리·시스템 시뮬레이션 및 디지털 트윈 검증
- **[mediocremaker.org](https://mediocremaker.org) & Mediocre Maker YouTube** — 브라우저 인터랙티브 데모, 설계·시뮬레이션 검증 및 실물 제작 콘텐츠

---

## 빠른 시작 (Quickstart)

### 1. 네이티브 Rust 빌드 및 테스트

```bash
git clone https://github.com/Mediocre-Maker/mmcad.git
cd mmcad

# Rust 테스트 실행 및 릴리스 바이너리(forma, forma-mcp) 빌드
cargo test --release --locked
cargo build --release

# 단위 지정 + --strict 다양체 검사 + 3D 프린팅 DFM 게이트 + .3mf 내보내기
./target/release/forma eval --strict --unit mm --print-check \
  --min-wall 0.8 --max-overhang 45 --bed 256x256x256 \
  --out enclosure.3mf <<'EOF'
units(mm)
enclosure = box(40, 30, 15, z0=0) | shell(2.0, open_top=true)
EOF
```

### 2. Node.js / WASM 로컬 실행 및 스모크 테스트

```bash
# Node/WASM/CLI/MCP 4종 스모크 테스트
npm test

# 로컬 WASM CLI 및 stdio MCP 서버 실행
node bin/forma.mjs eval --strict --out part.glb script.forma
node bin/forma-mcp.mjs
```

### 3. AI 에이전트 연동

자세한 벤치마크, `Forma-Pipe` 문법 및 MCP 설정 예시는 영문 기본 문서 [`README.md`](README.md), [`AGENTS.md`](AGENTS.md), [`SKILL.md`](SKILL.md)를 참고해 주세요.

---

## 업스트림 출처 및 라이선스 클린룸 경계

`Mediocre-Maker/mmcad`는 **`wrong-nebula/forma`**의 마지막 **MIT 라이선스** 커밋인 **`v0.4.1` (`53bfeb4e4dca6708ec0ca78be89b53878d0b1d85`)**에서 분기한 독립 저장소입니다.

업스트림이 **`GPL-3.0-or-later`**로 전환된 **`v0.4.2` (`2d6fa78ad0`)** 이후의 모든 변경 사항은 의도적으로 배제하며, 모든 신규 개발은 엄격한 MIT 클린룸 원칙 아래 독립적으로 수행합니다.

---

## 기여 안내 및 라이선스

- **기여 정책:** 버그 제보, 기능 제안, 피드백은 **GitHub Issues**로 환영합니다. 유지보수 범위와 라이선스 일관성을 위해 **외부 Pull Request는 받지 않습니다.** 자세한 내용은 [`CONTRIBUTING.md`](CONTRIBUTING.md)를 확인해 주세요.
- **라이선스:** MIT License — [`LICENSE`](LICENSE) 참조.
