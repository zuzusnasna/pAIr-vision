# pAIr-vision · AI 카메라 감독 서버

온라인 시험(pAIr)에서 응시자의 웹캠·휴대폰 사진을 GPU로 분석해 이상 상태를 잡아내는 추론 서버입니다. 모델은 의심 구간만 고르고, 확정과 기각은 사람이 합니다. 자동 탈락은 없습니다.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX_Runtime_GPU-005CED?logo=onnx&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![RunPod](https://img.shields.io/badge/RunPod-673AB7)

> 팀 프로젝트 pAIr의 비전 저장소입니다. 이 README는 포트폴리오용으로 다시 썼습니다. 원본은 [KosAmigo/pAIr-vision](https://github.com/KosAmigo/pAIr-vision)입니다.

## 내가 맡은 일

| 영역 | 내용 |
| --- | --- |
| **비전(AI 감독)** | 이 저장소 전체. 모델 선정과 교체, 묶음 추론, 규칙 엔진, 오탐 개선, 서버 보호 장치(서명 콜백, 모델 해시 검증), RunPod GPU Pod 켜기·끄기 자동화 |
| **실전 시험·감독 흐름** | 같은 팀의 back·front·docs 저장소에서 응시 흐름, 감독 이벤트 저장, 감독관 콘솔, 증거 사진 보관·파기를 함께 구현 |
| **기술분석서** | 설계 근거, 기술 선택 이유, 트러블슈팅 71건, 측정 기록을 한 권으로 정리: [PDF](docs/portfolio/pAIr_실전시험_기술분석서.pdf) |
| **발표** | 프로젝트 발표 자료 작성: [PPT](docs/portfolio/pAIr_상혁_포트폴리오.pptx) |

기간 2026-11-17 ~ 2026-12-09. 4개 저장소 git 이력 기준 내 커밋은 back 95, front 128, docs 85, vision 63건입니다(머지 제외, 기술분석서 집계).
비전 서버는 Python 약 12,600줄, 테스트 함수 292개입니다.

## 결과

| 측정 | 결과 |
| --- | --- |
| **오탐 / 미탐** (규칙 개선 전 → 후) | 오탐 **17 → 0**, 미탐 25 → 5 |
| **휴대폰 정상 사진 오탐률** | **42% → 0%** (웹캠은 0% 유지) |
| **20명 부하** (RTX A4500 1장, 20분) | 버린 사진 **0 / 47,994장**, 경고 지연 p95 **0.10초**, GPU 평균 17% (최대 63%) |
| **묶음 추론** | 1장 27ms → 16장 묶음 **4.4ms/장** |
| **모델 교체** (CPU) | OWLv2 6,131ms → D-FINE 296ms, **약 20배** 빠름 |
| **얼굴 검출** (웹캠 10장) | RTMW 10/10, MediaPipe 8/10 |

> **한계.** 정확도는 합성 사진과 직접 촬영한 사진 89장 기준이고, 부하 시험은 합성 사진을 Pod 안에서 쏜 값입니다. 실제 응시자 20명이 본 시험의 값이 아닙니다.
> 흐림 효과(정확도 78% → 28%)와 부분 가림(휴대폰, 81% → 64%)에는 여전히 약합니다. 시선 감지는 만들지 않았습니다.
> 근거 전부: [기술분석서](docs/portfolio/pAIr_실전시험_기술분석서.pdf) 6장 · 9장.

## 데모

### 1. 관리자가 추론 서버를 켜면 GPU Pod가 만들어진다
관리자 콘솔 버튼 한 번으로 RunPod에 GPU Pod가 생기고 준비됩니다. 아래는 실제 약 1분을 8초로 압축한 화면입니다. 기술분석서에는 처음 실기동 1회 기준 약 3분으로 기록했습니다.

<details>
<summary>추론 서버 켜기 GIF 보기</summary>

![추론 서버 켜기](docs/gif/vision-pod-start.gif)

</details>

### 2. 응시자가 자리를 비우면 경고가 뜬다
알림이 뜨고, 접어 둔 패널에도 경고 배지와 빨간 점이 나타납니다.

<details>
<summary>자리 비움 경고 GIF 보기</summary>

![자리 비움 경고](docs/gif/vision-away-warning.gif)

</details>

### 3. 감독관은 타임라인과 증거 사진으로 판정한다
이벤트 타임라인과 "얼굴 없음" 증거 구간입니다. 이벤트 앞 8초, 뒤 4초 사진을 붙여 사람이 확정하거나 기각합니다. (공개용으로 얼굴은 모자이크 처리했습니다.)

<details>
<summary>타임라인과 증거 GIF 보기</summary>

![이벤트 타임라인과 증거](docs/gif/vision-evidence-report.gif)

</details>

## 설계에서 내린 결정

| 결정 | 이유 (근거) |
| --- | --- |
| 분석을 브라우저가 아니라 **서버 GPU**에서 한다 | 응시자가 분석을 끄거나 값을 바꿀 수 있고, 느린 PC에서 메인 스레드를 76~87% 점유했으며, 아이폰 CPU 추론은 8~20초 걸려 연결이 끊겼습니다. |
| 전송은 **WebSocket, 초당 JPEG 1장**, 큐 길이 1 | 영상 스트림은 과합니다. 밀리면 오래된 사진을 버리고 최신 한 장만 봅니다. |
| 개방 어휘 모델(OWLv2)을 **D-FINE**으로 교체 | CPU 6,131ms → 296ms, 오탐도 줄었습니다. YOLO 계열은 AGPL 라이선스 부담으로 제외했습니다. |
| 규칙에 **지속 시간, 비율 80%, 히스테리시스, 쿨다운**을 겹침 | 프레임 하나의 검출은 흔들립니다. 대가는 반응 지연(손이 밖으로 나간 뒤 7초)이며, 이는 오탐 17 → 0과 맞바꾼 값입니다. |
| 추론 서버가 죽어도 시험은 계속, 구간은 `SUPERVISION_PAUSED`로 기록 | 사진 상시 저장은 추론 서버와 별개라, 감독관이 사후에 훑어볼 수 있습니다. |
| 개인정보 최소화 | 얼굴로 신원을 식별하지 않고, 서버는 불투명 키만 압니다. 사진은 디스크에 쓰지 않고 로그에도 남기지 않습니다. 서버 추론 사진은 3일 뒤 파기합니다. |

## 구조

```mermaid
sequenceDiagram
  participant P as 응시자 PC·휴대폰
  participant B as 백엔드 pAIr-back
  participant V as pAIr-vision (GPU)
  P->>B: JPEG 초당 1장
  B->>V: 최신 한 장만 전달 (밀리면 버림)
  V->>V: 묶음 추론 → 규칙 판정
  V->>B: 이벤트 콜백 (HMAC 서명)
  V->>B: Pod 주소 자동 등록 (60초마다)
```

| 구분 | 내용 |
| --- | --- |
| **웹캠 감지** | 얼굴 없음 · 여러 명 · 고개 돌림 · 고개 숙임 · 몸 이동 · 몸 돌림 |
| **휴대폰 감지** | 손이 키보드·마우스 밖 · 노트 · 태블릿 · 스마트워치 |
| **모델** | D-FINE-s COCO(키보드·마우스·노트), D-FINE-s Objects365(태블릿·스마트워치·다른 휴대폰), RTMW(YOLOX-tiny + RTMW-dw-l-m, 손·얼굴·몸) |
| **동작 위치** | RunPod GPU Pod. 관리자가 콘솔 버튼으로 켜고 끕니다. |
| **안전장치** | 모델 가중치 sha256 검증(다르면 시작 안 함), HMAC-SHA256 콜백, S3·DB 접근 없음 |

---

## 설치와 실행

### 빠른 시작

```powershell
uv sync
uv run pytest
$env:VISION_API_KEY = "dev-key"; uv run python -m pair_vision     # http://localhost:8000
```

Docker(CPU, 가짜 모델):

```powershell
docker compose up --build
curl.exe -H "Authorization: Bearer dev-key" http://localhost:8000/readyz
```

## 인터페이스

| 구분 | 내용 |
| --- | --- |
| `WS /v1/stream` | 바이너리 프레임(채널, seq, JPEG), 텍스트 `state` · `check` · `error` |
| REST | `POST /v1/sessions/{key}/start·mode·end`, `GET /healthz` · `/readyz` · `/metrics` |
| 이벤트 콜백 | `VISION_CALLBACK_URL`로 HMAC-SHA256 서명 POST, 실패 시 재시도 |
| 주소 자동 등록 | 모델 적재 뒤 백엔드 `/internal/vision/register`에 60초마다 알림 |

## 주요 환경 변수

비밀은 환경 변수 또는 RunPod Secrets로만 넣습니다.

| 이름 | 기본 | 설명 |
| --- | --- | --- |
| `VISION_API_KEY` | (필수) | 백엔드 Bearer 키 |
| `VISION_CALLBACK_URL` / `VISION_CALLBACK_SECRET` | 없음 | 콜백 주소 / 서명 비밀(16자 이상) |
| `VISION_DETECTOR` | `fake` | `fake` 또는 `real` |
| `VISION_BATCH` | `0` (이미지는 `1`) | 묶음 추론 |
| `VISION_MAX_SESSIONS` | `40` | 동시 세션 상한 |
| `VISION_RULES_PATH` | `configs/rules.default.yaml` | 규칙 파일 |

## 폴더 구조

| 경로 | 내용 |
| --- | --- |
| `src/pair_vision/` | 서버 본체 (`api` `session` `pipeline` `models` `rules` ...) |
| `configs/` | 규칙 파일, 모델 lock(`models.lock`) |
| `tools/` | 재생기, RunPod 스크립트, GPU 시험, 정확도 측정(`eval`) |
| `tests/` | 단위·통합 시험 |
| `Dockerfile`, `Dockerfile.gpu` | CPU 이미지 / RunPod GPU 이미지 (`main` push 시 자동 빌드) |

## 함께 보기

| 대상 | 링크 |
| --- | --- |
| 백엔드 | [pAIr-back](https://github.com/KosAmigo/pAIr-back) |
| 프런트 | [pAIr-front](https://github.com/KosAmigo/pAIr-front) |
| 문서 | [pAIr-docs](https://github.com/KosAmigo/pAIr-docs) |
| 배포·운영 | [실행과_운영.md](https://github.com/KosAmigo/pAIr-docs/blob/main/실행과_운영.md) |
| 카메라 감독 설명 | [AI_기능.md 4절](https://github.com/KosAmigo/pAIr-docs/blob/main/AI_기능.md#4-카메라-감독-추론) |

> 호출 규격과 감지 규칙은 백엔드(`pAIr-back` `domain/exam`)와 함께 바꿉니다.
