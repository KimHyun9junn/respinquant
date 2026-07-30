# EXAONE-4.5에 ReSpinQuant을 적용할 수 있는가?

## 결론

EXAONE-4.5-33B에는 LLaMA 논문의 **full ReSpinQuant R1/R2 residual rotation**을 latency 보존 형태로 그대로 적용할 수 없다.

실제 33B checkpoint에서 대표 layer를 streaming으로 측정한 결과, EXAONE의 post-norm bridge는 거의 full hidden rank(5120)를 요구했다. 따라서 rank-32 저랭크 보정으로는 표현할 수 없고, dense bridge를 online에 남기면 ReSpinQuant의 latency 이득이 사라진다.

권장 경로는 **internal attention rotation + W4 GPTQ + A4/KV4**다. post-attention 및 post-MLP residual edge의 R1/R2 transition은 사용하지 않는다.

---

## 왜 LLaMA와 EXAONE이 다른가?

LLaMA pre-norm 구조:

```text
x = x + Attention(RMSNorm(x))
x = x + MLP(RMSNorm(x))
```

EXAONE-4.5 reordered/post-norm 구조:

```text
a = Attention(x)
x = x + RMSNorm_attn(a)

m = MLP(x)
x = x + RMSNorm_mlp(m)
```

LLaMA에서는 RMSNorm scale을 projection weight에 offline fusion할 수 있다. 따라서 layer basis rotation을 projection weight에 합치고, residual 경로에는 rank-r 보정만 남길 수 있다.

EXAONE에서는 branch output이 RMSNorm을 통과한 직후 residual에 더해진다. output rotation `R`과 learned RMSNorm scale `D = diag(gamma)`는 보통 교환되지 않는다.

```text
R @ D != D @ R
```

따라서 정확한 target basis로 옮기려면 post-norm bridge가 필요하다.

```text
bridge = D^-1 @ R_branch @ D @ R_output.T
```

online 비용은 `bridge - I`의 저랭크 여부에 달려 있다. 이 차이가 low-rank가 아니면 dense 5120×5120 연산이 필요하다.

---

## 실험 설정

| 항목 | 값 |
|---|---|
| 모델 | `LGAI-EXAONE/EXAONE-4.5-33B` |
| hidden size | 5120 |
| decoder layers | 64 |
| 대표 layer | 0, 16, 32, 63 |
| sequence length | 64 |
| calibration | layer당 1 step, LR 0.001 |
| residual rank | 16 |
| latency rank budget | 32 |
| 실행 방식 | safetensors shard streaming, decoder layer별 CPU→GPU 이동 |

전체 33B를 GPU에 올리지 않았다. embedding과 decoder layer를 순서대로 읽어 FP hidden state를 전달했고, 대표 layer에서만 rotation state를 학습/측정했다.

---

## 실측 결과

| Layer | Edge | Residual rank | Bridge rank | Total rank | Rank-32 admission |
|---:|---|---:|---:|---:|---|
| 0 | Attention | 16 | 5111 | 5127 | 거절 |
| 0 | MLP | 16 | 5120 | 5136 | 거절 |
| 16 | Attention | 16 | 5118 | 5134 | 거절 |
| 16 | MLP | 16 | 5110 | 5126 | 거절 |
| 32 | Attention | 16 | 5119 | 5135 | 거절 |
| 32 | MLP | 16 | 5119 | 5135 | 거절 |
| 63 | Attention | 16 | 5116 | 5132 | 거절 |
| 63 | MLP | 16 | 5120 | 5136 | 거절 |

bridge rank가 5110~5120으로 hidden size와 사실상 같다. 즉 bridge는 저랭크가 아니며, rank-32 online kernel로 대체할 수 없다.

원본 JSON: `outputs/exaone45-representative-profile-v4.json`

---

## 채택할 방식

### 사용한다

- 모든 decoder layer의 W4 GPTQ: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
- A4 activation quantization 및 KV4 cache quantization
- attention 내부 V→O per-head rotation(R3): 입력/출력이 attention 내부에서 상쇄되므로 post-norm bridge가 필요 없음
- Q/K per-head Hadamard rotation(R4/R5 계열): attention score 불변성을 지키는 범위에서 사용

### 사용하지 않는다

- post-attention residual edge의 R1/R2 transition
- post-MLP residual edge의 R1/R2 transition
- dense post-norm bridge
- high-rank post-norm bridge를 low-rank인 것처럼 export하는 방식

---

## 기대 효과와 한계

이 경로는 full ReSpinQuant보다 rotation 자유도가 작으므로 W4A4 정확도 개선 폭은 작을 수 있다. 대신 residual마다 dense bridge를 추가하지 않으므로 latency 이득은 유지한다.

정확도는 다음 baseline과 비교해야 한다.

```text
FP16/BF16
W4 GPTQ
W4A4/KV4 GPTQ
W4A4/KV4 + attention internal rotation
```

성공 기준은 `W4A4/KV4 + attention internal rotation`이 GPTQ baseline보다 PPL을 개선하면서 latency/throughput이 기존 W4A4 kernel과 거의 같은 수준을 유지하는 것이다.

---

## 구현 상태

- EXAONE post-norm bridge 수학 구현 및 tiny full-rank output 동치 테스트 완료
- representative layer admission profiler 완료
- 실제 EXAONE-4.5-33B streaming profile 완료
- 전체 테스트 통과

다음 구현 대상은 W4 GPTQ/A4/KV4 runner에 attention internal rotation을 연결하고, PPL 및 latency를 실제로 비교하는 것이다.
