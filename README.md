# observer

Detector de anomalias client-side em Go puro para sinais passivos de serviços em Kubernetes, com arquitetura hexagonal e Isolation Forest incremental.

Os metadados técnicos do serviço ficam em [`service.yaml`](service.yaml) e os hiperparâmetros padrão do detector ficam em [`internal/detector/domain/config.go`](internal/detector/domain/config.go).

## Arquitetura hexagonal

O núcleo de detecção fica isolado sob `internal/detector/`, sem acoplamento à coleta no Kubernetes ou ao transporte HTTP:

- `internal/detector/domain/`: modelos imutáveis e validações (`Sample`, `Config`, `Result`, `AlertName`, `AlertState`) e erros de domínio (`errors.go`).
- `internal/detector/ports/`: portas de entrada (`Detector`) e saída (`WindowStore`, `AnomalyScorer`, `RotatingScorer`).
- `internal/detector/adapters/buffer/`: `RingBuffer` circular de capacidade fixa por serviço e `ServiceBuffers` (`WindowStore` seguro para concorrência).
- `internal/detector/adapters/iforest/`: implementação em Go puro do Isolation Forest (`MLMath`, `IsolationTree`, `IsolationForest`), com suporte a rotação incremental de árvores.
- `internal/detector/app/`: orquestração em `AnomalyDetector`, controle de rotação e congelamento em `BaselineRotator` e atribuição de causa dominante em `AttributeDominantAlert`.

## Como o detector funciona

### Vetor de features

Cada janela validada (`domain.Sample`) alimenta um vetor fixo de 4 dimensões (`domain.NumFeatures`), na ordem retornada por `Sample.Features()`:

1. `latency_ms`: latência observada em milissegundos (`>= 0`).
2. `error_rate`: taxa de erros normalizada em `[0, 1]`.
3. `request_rate`: taxa de requisições (`>= 0`), usada **apenas como contexto** no modelo para diferenciar picos legítimos de tráfego de degradações reais; nunca gera alerta próprio.
4. `pod_health`: saúde dos pods normalizada em `[0, 1]`.

### Isolation Forest incremental

- `MLMath` calcula o fator de normalização $c(n)$, o limite de profundidade $\lceil \log_2(\psi) \rceil$, a amostragem sem reposição e o score normalizado $s(x, n) = 2^{-E(h(x)) / c(n)} \in [0, 1]$. Scores próximos de `1.0` indicam anomalias isoladas perto da raiz; próximos de `0.5` indicam pontos típicos; próximos de `0.0` indicam pontos densos dentro do padrão normal.
- `ServiceBuffers` mantém um `RingBuffer` isolado por `service_id` com capacidade `WindowSize` (padrão `256`).
- **Warmup (`WarmupSize`, padrão `64`)**: acumula janelas saudáveis antes de instanciar o modelo, treinando a floresta inicial na janela completa de warmup para evitar modelos degenerados em janelas unitárias, enquanto suprime alertas de ML.
- **Rotação FIFO (`RotationInterval` / `RotationBatchSize`, padrões `64` / `10`)**: a cada *K* janelas normais, `BaselineRotator` aciona `RotateOldest` para substituir em ordem FIFO as árvores mais antigas usando uma subamostra recente da janela, preservando `maxDepth` para manter os comprimentos de caminho comparáveis.
- **Congelamento durante anomalia**: enquanto um alerta está ativo (`SetAnomalyActive(..., true)`), atualizações da janela de baseline e rotações de árvores ficam congeladas (sem zerar o contador de rotação) para evitar que amostras anômalas contaminem o modelo.

### Histerese, fallback e catálogo canônico

- **Histerese (*N* disparo / *M* resolução)**: após o warmup, o alerta só entra em `firing` após `FireConsecutive` (padrão `3`) janelas consecutivas com `score >= ScoreThreshold` (padrão `0.65`), evitando incluir amostras suspeitas no baseline durante a contagem. A resolução (`resolved`) exige `ResolveConsecutive` (padrão `5`) janelas normais consecutivas. Em janelas normais, o detector também atualiza `BaselineScore` via média móvel exponencial (EMA).
- **Fallback imediato `unavailable`**: quando `Sample.Unavailable` é verdadeiro, o detector dispara `unavailable` imediatamente com score `1.0`, ignorando warmup e a contagem *N* de disparo, e congela o baseline até que *M* janelas saudáveis consecutivas resolvam o alerta.
- **Catálogo canônico de alertas (`domain.AlertName`)**:
  - `unavailable`: indisponibilidade determinística do serviço.
  - `error-rate-anomaly`: elevação dominante em `error_rate`.
  - `latency-anomaly`: elevação dominante em `latency_ms`.
  - `pod-health-anomaly`: queda dominante em `pod_health`.

Quando um alerta de ML dispara, `AttributeDominantAlert` calcula o z-score direcional de cada sinal elegível em relação ao snapshot atual da janela normal, desempatando na ordem determinística `error-rate-anomaly` > `latency-anomaly` > `pod-health-anomaly`.

## Testes, paridade e benchmarks

Validação estática, build e suíte de testes com detector de corrida:

```bash
go vet ./...
go build ./...
go test -race -v ./...
```

Oráculo de paridade em Python (apenas biblioteca padrão, uso restrito a dev/CI):

```bash
python3 scripts/iforest_oracle.py --verify --output /tmp/iforest-oracle.json
IFO_ORACLE_FIXTURE=/tmp/iforest-oracle.json go test -v -run TestOracleFixtureParity ./internal/detector/adapters/iforest
```

Benchmarks sintéticos de avaliação contínua do detector:

```bash
go test -run='^$' -bench=. -benchmem -benchtime=200ms ./internal/detector/app
```
