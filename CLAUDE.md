# mmcad

Mediocre Maker의 Pure-Rust 헤드리스 3D 다각형 메쉬(polyhedral mesh) 모델링 엔진 저장소(`Mediocre-Maker/mmcad`).
`wrong-nebula/forma`의 마지막 MIT 커밋인 `v0.4.1` (`53bfeb4e4dca6708ec0ca78be89b53878d0b1d85`)을 베이스로 한 독립 저장소이며, 1단계에서는 기존 호환성·안정성을 위해 내부 Rust 크레이트명(`crates/forma-*`), 바이너리명(`forma`, `forma-mcp`), DSL명(`Forma-Pipe`)을 그대로 유지한다.

## 커널 정체성 (정직한 스펙 유지)
- **엔진 성격**: 이중 정밀도(double-precision) watertight 다각형 메쉬(polyhedral mesh) 기반 모델링·CSG 불린·검증 엔진이다.
- **STEP 출력 범위**: `.step` 내보내기는 평면 패싯 기반 ISO 10303-21 솔리드 출력이며, 해석적 원통(analytic cylinder)이나 NURBS B-rep 커널이 아님을 문서와 진단에서 항상 정직하게 유지한다.

## Mediocre Maker 공개 생태계 연동
- **`mmcad` (`Mediocre-Maker/mmcad`)**: 파라메트릭 3D 지오메트리 생성, watertight/비다양체(`WT=ok NM=0`)/공차(`clearance`)/단면(`section`) 검증 및 `.3mf`/`.stl`/`.step`/`.glb`/`.svg`/`.png` 산출물 생성을 담당한다.
- **`mmgadget` (`Mediocre-Maker/mmgadget`)**: 물리 기구 설계, 공차·조립 검증 및 3D 프린팅(`.3mf`/`.stl`/`.step`) 워크플로와 연동한다.
- **`mmsim` (`Mediocre-Maker/mmsim`)**: 물리·시스템 시뮬레이션 및 디지털 트윈 환경에서 `mmcad`로 생성한 `.glb` 3D 에셋을 활용한다.
- **공개 채널**: 브라우저 데모는 `mediocremaker.org`, 제작·시뮬레이션 검증 과정은 Mediocre Maker YouTube 채널로 공유한다.

## MIT / GPL 클린룸 규칙 (AI 에이전트 필수 준수)
1. **업스트림 GPL 코드 유입 엄금**: `wrong-nebula/forma` `v0.4.2` (`2d6fa78ad0`, `GPL-3.0-or-later`) 이후 커밋·PR·코드는 **절대** `fetch`, `cherry-pick`, 복사, 번역, 포팅하거나 참고해 구현하지 않는다.
2. **독립 구현 원칙**: 모든 버그 수정, 성능 개선, 신규 기능은 `v0.4.1` MIT 코드베이스 위에서 독립적으로 직접 설계·구현한다.
3. **허용 의존성 라이선스**: 새로 추가하는 Rust/Node 의존성은 `MIT`, `Apache-2.0`, `BSD`, `ISC`, `Zlib`, `Unlicense` 등 permissive 라이선스만 허용하며 copyleft 계열 의존성 추가를 금지한다.
4. **MIT 출처 이력 보존**: `2ea700bd13..53bfeb4e4d` 베이스라인 커밋 이력은 MIT 라이선스 출처 입증을 위해 절대 스쿼시·리라이트하지 않는다.

## 공개 저장소 위생 및 기여 정책
- **기여 정책**: MIT 공개 저장소이며 외부 Pull Request는 받지 않고 GitHub Issues로만 버그 제보·아이디어·피드백을 접수한다(`CONTRIBUTING.md` 참조).
- **공개 저장소 위생**: 코드·문서·커밋 메시지에 비공개 저장소명, 로컬 절대경로, 머신 호스트명, 개인 실명·개인 이메일, 계정·토큰·인증 운영 규칙을 절대 기재하지 않는다.
- **커밋 위생**: `Co-Authored-By` 트레일러나 내부 세션 식별자를 커밋 메시지에 넣지 않으며, `target/` 등 빌드 산출물을 추적 파일에 커밋하지 않는다.

## 빌드 및 검증 명령
```sh
cargo test
cargo build --release
npm test
```
- 선택 HTTP 워커 빌드: `cargo build --release -p forma-server`
- WASM 바이너리 재빌드(`wasm32-unknown-unknown` 필요): `npm run build:wasm`
