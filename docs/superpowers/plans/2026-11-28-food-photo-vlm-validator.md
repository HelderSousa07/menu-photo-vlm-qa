# Validador de fotos de cardápio com VLM + automação de QA — plano de implementação

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Um validador local de fotos de cardápio baseado em VLM, exposto como API, e uma automação de QA que mede a precisão dele com um dataset rotulado e aprova/reprova a versão.

**Architecture:** Pacote Python `menuqa` com quatro partes: `vlm`+`validator` (uma chamada ao Ollama por imagem, motivo só para regras reprovadas), `service` (FastAPI, zip de até 20 imagens), `dataset` (baixa Food-101, folhas de contato para revisão humana, gera defeitos, escreve o gabarito) e `harness` (lotes, métricas, histórico, relatório HTML, gate).

**Tech Stack:** Python 3.12, FastAPI + uvicorn + python-multipart, httpx, Pillow, Jinja2, pytest. Ollama local com `qwen2.5vl:7b`.

**Spec:** `docs/superpowers/specs/2026-11-28-food-photo-vlm-validator-design.md`

## Global Constraints

- Tudo gratuito e local; nenhuma chave de API.
- Modelo: `qwen2.5vl:7b` em `http://localhost:11434`, `temperature 0`. No Windows o executável fica em `%LOCALAPPDATA%\Programs\Ollama\ollama.exe` (não está no PATH).
- Regras (ids exatos): `no_text`, `no_hands`, `matches_name`, `real_photo`, `whole_centered`. Imagem aprovada ⇔ todas `true`.
- Máximo de **20 imagens** por chamada ao serviço.
- Dataset de teste: 5 categorias × 40 (20 certas + 4 erradas por regra, um defeito por imagem). Ajuste: 5 × 10 (5 certas + 1 por regra). Sem sobreposição.
- Gate: acurácia em nível de imagem ≥ **0.94** (positivo = rejeitada). Código de saída 0 se passa, 1 se não.
- Imagens (`data/`) e execuções (`runs/`) ficam fora do git; gabaritos (`labels/`) entram.
- Regressão completa (200 imagens) em ~15 min.

## Review Focus

1. Ollama parado ou modelo ausente → serviço responde 503 com mensagem clara; automação para, e os lotes já salvos continuam no disco.
2. VLM devolve JSON inválido ou sem alguma regra → uma nova tentativa; se falhar de novo, a imagem volta com `error` e conta como **erro de predição** nas métricas (nunca some do total), listada no relatório.
3. Execução interrompida no meio → `--resume <pasta>` pula lotes já salvos e continua.
4. Arquivo corrompido ou não-imagem no zip, ou nome no manifest sem arquivo → 400 dizendo qual arquivo.
5. Nomes com acento (`Hambúrguer`) no manifest e nos CSVs no Windows → ler/escrever sempre em UTF-8.

---

## File Structure

```
pyproject.toml            deps, pytest config, pacote em src/
.gitignore                .venv/ data/ runs/ __pycache__/
README.md                 estudo de caso (Task 8)
src/menuqa/
  rules.py                RULES, CATEGORIES
  vlm.py                  OllamaClient
  validator.py            validate(), Verdict
  service.py              create_app()
  dataset/fetch.py        baixa Food-101 → data/raw/<cat>/NNN.jpg
  dataset/sheets.py       folhas de contato → data/sheets/
  dataset/defects.py      add_text, crop_off_center, cartoonize
  dataset/build.py        review.csv + raw → data/{test,tune}/ + labels/{test,tune}.csv
  harness/batches.py      chunk(), make_zip()
  harness/run.py          CLI principal
  harness/metrics.py      Confusion, compute_metrics()
  harness/history.py      compare_runs()
  harness/report.py       render_report()
  harness/templates/report.html.j2
labels/review.csv, labels/test.csv, labels/tune.csv
tests/test_*.py
```

---

### Task 1: Esqueleto do projeto, regras e métricas

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/menuqa/__init__.py`, `src/menuqa/rules.py`, `src/menuqa/harness/__init__.py`, `src/menuqa/harness/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Produces:
  - `rules.RULES: list[str] = ["no_text", "no_hands", "matches_name", "real_photo", "whole_centered"]`
  - `rules.RULE_TEXT: dict[str, str]` — descrição em inglês de cada regra para o prompt (texto da tabela 7.1 do spec)
  - `rules.CATEGORIES: dict[str, str] = {"pizza": "Pizza", "hamburger": "Hambúrguer", "sushi": "Sushi", "chocolate_cake": "Bolo de chocolate", "french_fries": "Batata frita"}` (chave = label Food-101, valor = nome do item)
  - `metrics.Confusion` (dataclass: `tp, tn, fp, fn: int`; properties `total, accuracy, precision, recall, f1: float`, 0.0 quando o denominador é 0)
  - `metrics.confusion(y_true: list[bool], y_pred: list[bool]) -> Confusion` (True = rejeitada / regra violada)
  - `metrics.compute_metrics(rows: list[dict]) -> dict` — `rows` são linhas do gabarito juntadas ao resultado: chaves `file, category, expected ("aprovada"|"rejeitada"), violated_rule ("" ou id), approved (bool|None), rules (dict[str,bool]|None), error (str|None)`. Retorna `{"overall": Confusion, "by_category": {cat: Confusion}, "by_rule": {rule: Confusion}, "right_reason_rate": float, "errors": int}`

- [ ] **Step 1:** `git init`; criar `.venv` (`py -3.12 -m venv .venv`), `pyproject.toml` com deps (fastapi, uvicorn, python-multipart, httpx, pillow, jinja2; dev: pytest) e `pip install -e .[dev]`. `.gitignore` conforme File Structure.
- [ ] **Step 2: Testes que falham** em `tests/test_metrics.py`:

```python
def test_confusion_counts_and_rates():
    c = confusion([True, True, False, False, True], [True, False, False, True, True])
    assert (c.tp, c.fn, c.tn, c.fp) == (2, 1, 1, 1)
    assert c.accuracy == 0.6 and c.precision == 2/3 and c.recall == 2/3

def test_zero_denominators_give_zero():
    c = confusion([False], [False])
    assert c.precision == 0.0 and c.recall == 0.0 and c.f1 == 0.0

def test_error_rows_count_as_wrong():
    rows = [row(expected="rejeitada", violated="no_text", approved=None, rules=None, error="bad json"),
            row(expected="aprovada", approved=None, rules=None, error="bad json")]
    m = compute_metrics(rows)
    assert m["overall"].accuracy == 0.0 and m["errors"] == 2

def test_per_rule_and_right_reason():
    ok = {r: True for r in RULES}
    rows = [row(expected="rejeitada", violated="no_text", approved=False, rules={**ok, "real_photo": False}),
            row(expected="rejeitada", violated="no_text", approved=False, rules={**ok, "no_text": False}),
            row(expected="aprovada", approved=True, rules=ok)]
    m = compute_metrics(rows)
    assert m["overall"].accuracy == 1.0
    assert m["right_reason_rate"] == 0.5
    assert m["by_rule"]["no_text"].tp == 1 and m["by_rule"]["no_text"].fn == 1
    assert m["by_rule"]["real_photo"].fp == 1
```

`row(...)` é um helper local do teste que monta o dict com `file`/`category` fixos.
- [ ] **Step 3:** Rodar `.venv\Scripts\python -m pytest tests/test_metrics.py -v` → FAIL (import).
- [ ] **Step 4:** Implementar `rules.py` e `metrics.py`. Linha com `error`: no nível da imagem, a predição é o oposto do esperado; no nível da regra, a regra violada conta como FN e as demais são ignoradas. `right_reason_rate` = entre imagens esperadas rejeitadas e preditas rejeitadas, fração com `rules[violated_rule] is False`.
- [ ] **Step 5:** Rodar os testes → PASS. Commit `feat: rules and confusion-matrix metrics`.

### Task 2: Cliente do VLM e validador

**Files:**
- Create: `src/menuqa/vlm.py`, `src/menuqa/validator.py`
- Test: `tests/test_vlm.py`, `tests/test_validator.py`

**Interfaces:**
- Consumes: `RULES`, `RULE_TEXT`
- Produces:
  - `vlm.PROMPT_VERSION = "v1"`
  - `vlm.VLMUnavailable(Exception)`; `vlm.VLMBadOutput(Exception)`
  - `vlm.OllamaClient(model="qwen2.5vl:7b", url="http://localhost:11434", http: httpx.Client | None = None)` com `.version -> str` (`f"{model}@{PROMPT_VERSION}"`), `.check(image: bytes, item_name: str) -> dict[str, bool]`, `.explain(image: bytes, item_name: str, failed: list[str]) -> dict[str, str]`, `.warmup() -> None`
  - `validator.Verdict` (dataclass: `approved: bool | None, rules: dict[str,bool] | None, reasons: dict[str,str], time_ms: int, error: str | None`)
  - `validator.validate(image: bytes, item_name: str, client) -> Verdict` (`client` é qualquer objeto com `check`/`explain`)

- [ ] **Step 1: Testes que falham** (`httpx.MockTransport` para o Ollama; um `FakeClient` simples para o validador):

```python
def test_check_sends_schema_with_all_rules_and_temperature_zero(): ...
    # captura o body: body["format"]["required"] == RULES; body["options"]["temperature"] == 0; body["stream"] is False
    # images[0] é o base64 da imagem; o prompt contém o item_name
def test_check_retries_once_then_raises_bad_output(): ...   # 2 respostas inválidas → VLMBadOutput, 2 requisições feitas
def test_connection_error_raises_unavailable(): ...         # transporte lança httpx.ConnectError → VLMUnavailable
def test_explain_schema_only_has_failed_rules(): ...        # failed=["no_text"] → body["format"]["required"] == ["no_text"]

def test_validate_all_pass_skips_explain(): ...             # approved True, reasons == {}, explain não chamado
def test_validate_failed_rule_gets_reason(): ...            # check devolve no_hands False → approved False, reasons tem só "no_hands"
def test_validate_bad_output_becomes_error_verdict(): ...   # check lança VLMBadOutput → approved None, error preenchido
def test_validate_unavailable_propagates(): ...             # VLMUnavailable não é engolido
```

- [ ] **Step 2:** Rodar `pytest tests/test_vlm.py tests/test_validator.py -v` → FAIL.
- [ ] **Step 3:** Implementar. Prompt de `check`: papel de revisor de fotos de cardápio de delivery, nome do item, as cinco regras de `RULE_TEXT`, "answer `true` if the photo complies". Schema: `{rule: {"type": "boolean"}}`. `explain` pede uma frase curta por regra reprovada. `warmup` faz um `check` com uma imagem 64×64 branca e ignora o resultado. Timeout httpx de 120 s (a primeira carga leva ~170 s: `warmup` usa 300 s).
- [ ] **Step 4:** Rodar → PASS. Commit `feat: ollama client and validator`.

### Task 3: Serviço HTTP

**Files:**
- Create: `src/menuqa/service.py`
- Test: `tests/test_service.py`

**Interfaces:**
- Consumes: `validate`, `OllamaClient`, `VLMUnavailable`
- Produces:
  - `service.create_app(client) -> FastAPI`; `service.app = create_app(OllamaClient())` para `uvicorn menuqa.service:app`
  - `POST /validate` — multipart, campo `batch` (zip). O zip tem imagens + `manifest.csv` (UTF-8, colunas `file,item_name`). Resposta 200: `{"validator_version": str, "results": [{"file", "approved", "rules", "reasons", "time_ms", "error"}]}` na ordem do manifest.
  - `POST /warmup` → `{"ok": true}`
  - Erros: 400 (`{"detail": ...}`) para >20 imagens, sem manifest, arquivo do manifest ausente no zip, imagem que Pillow não abre (nomeando o arquivo); 503 quando `VLMUnavailable`.

- [ ] **Step 1: Testes que falham** com `fastapi.testclient.TestClient` e um cliente falso:

```python
def test_validates_batch_in_manifest_order(): ...          # 3 imagens → 3 results, files na ordem do manifest, version do fake
def test_rejects_more_than_20_images(): ...                # 21 → 400, "20" no detail
def test_missing_manifest_or_file_is_400(): ...
def test_corrupt_image_named_in_400(): ...                 # bytes aleatórios "x.jpg" → 400, "x.jpg" no detail
def test_accented_item_name_reaches_client(): ...          # "Hambúrguer" chega intacto ao fake
def test_vlm_down_returns_503(): ...
```

- [ ] **Step 2:** Rodar → FAIL. **Step 3:** Implementar com `zipfile` + `csv` sobre `io.TextIOWrapper(..., encoding="utf-8-sig")`. **Step 4:** Rodar → PASS.
- [ ] **Step 5:** Teste manual: `.venv\Scripts\uvicorn menuqa.service:app --port 8000`, enviar um zip com uma foto do spike → resposta com as 5 regras. Commit `feat: validation service`.

### Task 4: Gerador de defeitos

**Files:**
- Create: `src/menuqa/dataset/__init__.py`, `src/menuqa/dataset/defects.py`
- Test: `tests/test_defects.py`

**Interfaces:**
- Produces (todas puras, `rng: random.Random` para determinismo):
  - `add_text(img: Image.Image, rng) -> Image.Image` — texto tipo marca d'água/preço ("PROMO -30%", "@restaurante", "R$ 29,90"...) em posição e cor aleatórias, fonte ≥ 6% da altura, semi-transparente
  - `crop_off_center(img, rng) -> Image.Image` — recorta 45–60% de um canto, cortando o prato
  - `cartoonize(img, rng) -> Image.Image` — posterize + realce de bordas + quantização de cores (só Pillow)
  - `DEFECTS: dict[str, Callable] = {"no_text": add_text, "whole_centered": crop_off_center, "real_photo": cartoonize}`

- [ ] **Step 1: Testes que falham:** cada função devolve imagem RGB diferente da original; mesma seed → bytes idênticos; `crop_off_center` reduz a área para ≤ 60%; `DEFECTS` tem exatamente as três chaves.
- [ ] **Step 2–4:** FAIL → implementar → PASS.
- [ ] **Step 5:** Gerar 3 exemplos de cada em `data/samples/` e **mostrar ao autor** para ele confirmar que o defeito é visível (um texto ilegível ou um recorte sutil vira rótulo errado). Ajustar parâmetros se ele pedir. Commit `feat: defect generators`.

### Task 5: Dataset — download, revisão humana e montagem

**Files:**
- Create: `src/menuqa/dataset/fetch.py`, `src/menuqa/dataset/sheets.py`, `src/menuqa/dataset/build.py`, `labels/review.csv`, `labels/test.csv`, `labels/tune.csv`
- Test: `tests/test_build.py`

**Interfaces:**
- Consumes: `CATEGORIES`, `RULES`, `DEFECTS`
- Produces:
  - `python -m menuqa.dataset.fetch` — 150 imagens por categoria do split `train` do Food-101 via `https://datasets-server.huggingface.co/filter?dataset=ethz/food101&config=default&split=train&where="label"=<id>&offset=<n>&length=100` (ids pelo `features` da resposta), salvas em `data/raw/<cat>/000.jpg`…`149.jpg`. Pula arquivos já baixados.
  - `python -m menuqa.dataset.sheets` — `data/sheets/<cat>_<k>.jpg`, grades 5×6 com o número do arquivo sobre cada miniatura.
  - `labels/review.csv` (UTF-8): `category,raw_file,status` com `status ∈ {clean, hands}`; arquivo ausente = descartado.
  - `build.build(review_rows: list[dict], raw_dir: Path, out_dir: Path, seed: int = 42) -> tuple[list[dict], list[dict]]` (linhas de teste, linhas de ajuste) e `python -m menuqa.dataset.build` que grava `data/test/<cat>/`, `data/tune/<cat>/`, `labels/test.csv`, `labels/tune.csv` com as colunas do spec: `file,category,item_name,expected,violated_rule,origin,human_reviewed`.
  - Regras de montagem por categoria: limpas embaralhadas com a seed; teste = 20 limpas originais + 4 por regra; ajuste = 5 limpas + 1 por regra. `no_text`/`whole_centered`/`real_photo` aplicam `DEFECTS` em limpas não usadas; `matches_name` usa uma limpa desta categoria com o `item_name` da próxima categoria na ordem de `CATEGORIES`; `no_hands` usa fotos `hands`. Nenhum arquivo bruto aparece duas vezes. Se faltar imagem, erro dizendo categoria e quantas faltam.

- [ ] **Step 1: Testes que falham** em `tests/test_build.py` com um `raw_dir` sintético (imagens de cor sólida geradas no `tmp_path`):

```python
def test_counts_per_split_and_rule(): ...      # teste: 40 por categoria, 20 aprovadas, 4 por regra; ajuste: 10, 5, 1
def test_no_raw_file_reused(): ...
def test_matches_name_uses_other_category_name(): ...
def test_deterministic_with_seed(): ...
def test_not_enough_images_raises_with_category(): ...
```

- [ ] **Step 2–4:** FAIL → implementar fetch, sheets e build → PASS.
- [ ] **Step 5:** Rodar `fetch` e `sheets`. **PARAR e pedir ao autor** para revisar as folhas e preencher `labels/review.csv` (precisa de ≥ 45 `clean` e ≥ 5 `hands` por categoria: teste 20 + 12 defeitos + 4 `matches_name`, ajuste 5 + 3 + 1). Se faltar `hands`, rodar `fetch` com mais imagens só daquela categoria e gerar novas folhas.
- [ ] **Step 6:** Rodar `build`; conferir contagens nos CSVs. Commit `feat: labeled dataset build` (inclui `labels/`, não `data/`).

### Task 6: Lotes e execução com retomada

**Files:**
- Create: `src/menuqa/harness/batches.py`, `src/menuqa/harness/run.py`
- Test: `tests/test_batches.py`, `tests/test_run.py`

**Interfaces:**
- Consumes: formato do serviço (Task 3), `labels/*.csv`
- Produces:
  - `batches.chunk(items: list, size: int = 20) -> list[list]`
  - `batches.make_zip(rows: list[dict], data_dir: Path) -> bytes` (imagens + `manifest.csv` UTF-8)
  - `run.execute(rows, data_dir: Path, run_dir: Path, http: httpx.Client) -> list[dict]` — salva `run_dir/batch_NNN.json` (resposta crua) logo após cada lote, pula lotes cujo arquivo já existe, devolve linhas do gabarito juntadas aos resultados (formato de `compute_metrics`)
  - CLI `python -m menuqa.harness.run [--split test|tune] [--category <cat>] [--url http://localhost:8000] [--resume runs/<id>]` — cria `runs/<YYYYmmdd-HHMMSS>/`, chama `/warmup` (fora da medição), executa, grava `results.json` e `meta.json` (`validator_version`, split, categoria, duração total, segundos/imagem), chama métricas/histórico/relatório (Task 7) e sai com 0/1 pelo gate.

- [ ] **Step 1: Testes que falham:**

```python
def test_chunk_45_gives_20_20_5(): ...
def test_zip_has_images_and_utf8_manifest(): ...                 # "Hambúrguer" sobrevive ao ida-e-volta
def test_execute_saves_each_batch_and_joins_labels(tmp_path): ... # httpx.MockTransport; 45 linhas → 3 arquivos batch_*.json
def test_resume_skips_saved_batches(tmp_path): ...               # batch_000 já existe → só 2 requisições
def test_503_stops_and_keeps_saved_batches(tmp_path): ...        # 2º lote 503 → exceção, batch_000.json continua
```

- [ ] **Step 2–4:** FAIL → implementar → PASS. Commit `feat: batch runner with resume`.

### Task 7: Histórico, relatório HTML e gate

**Files:**
- Create: `src/menuqa/harness/history.py`, `src/menuqa/harness/report.py`, `src/menuqa/harness/templates/report.html.j2`
- Modify: `src/menuqa/harness/run.py` (ligar métricas → histórico → relatório → gate)
- Test: `tests/test_history.py`, `tests/test_report.py`

**Interfaces:**
- Consumes: `compute_metrics`, `results.json`/`meta.json` de runs anteriores
- Produces:
  - `history.previous_run(runs_dir: Path, current: Path, split: str, category: str | None) -> Path | None` — a run mais recente antes da atual com o mesmo split e categoria
  - `history.compare_runs(cur_rows, prev_rows) -> dict` — `{"accuracy_delta": float, "by_category_delta": {...}, "by_rule_delta": {...}, "fixed": [file], "broken": [file]}` (acerto da imagem mudou)
  - `report.render_report(run_dir: Path, metrics: dict, rows: list[dict], meta: dict, comparison: dict | None, data_dir: Path, threshold: float = 0.94) -> Path` — escreve `run_dir/report.html`
  - `run.GATE = 0.94`

- [ ] **Step 1: Testes que falham:**

```python
def test_compare_lists_fixed_and_broken(): ...
def test_previous_run_matches_split_and_category(tmp_path): ...
def test_report_has_matrices_and_misclassified_only(tmp_path): ...
    # HTML contém "Aprovada"/"Reprovada" no veredito da versão, a acurácia formatada, uma tabela por regra,
    # <img> só para FP/FN/erros (não para acertos), com o motivo do modelo
def test_gate_exit_codes(): ...   # 0.94 → 0; 0.9399 → 1
```

- [ ] **Step 2–4:** FAIL → implementar → PASS. O relatório tem: veredito da versão (acurácia vs 0.94) no topo; matriz geral; métricas (acurácia, precisão, recall, F1, taxa de "motivo certo", erros); tabela por categoria e por regra; tempo médio por imagem; comparação com a run anterior (se houver); galeria de FP, FN e erros com esperado vs. predito e motivos. Miniaturas com caminho relativo para `data/` (o relatório não é publicado). Aviso visível quando a run for parcial (só uma categoria).
- [ ] **Step 5:** Commit `feat: report, history and gate`.

### Task 8: Primeira regressão real e README do estudo de caso

**Files:**
- Create: `README.md`

- [ ] **Step 1:** Com o serviço rodando, `python -m menuqa.harness.run --split test`. Conferir: termina em ~15 min, `report.html` abre, contagens batem com 200 imagens.
- [ ] **Step 2:** Se acurácia < 0.94: iterar o prompt **só com `--split tune`**, subindo `PROMPT_VERSION` a cada mudança; depois uma única run de `--split test`. Se ainda ficar abaixo, isso é o resultado.
- [ ] **Step 3:** README com: problema (fotos de cardápio), as 5 regras, arquitetura, como reproduzir (Ollama + fetch + revisão + build + serviço + run), metodologia (gabarito revisado por humano, defeitos injetados, conjunto de ajuste separado, gate de 94%), resultados reais da run (números, não estimativas) e próximos passos (comparar Claude, Gemini e Jev).
- [ ] **Step 4:** `grep` no repositório pelos termos proibidos que o autor indicar antes do primeiro push. Commit `docs: case study readme`.
