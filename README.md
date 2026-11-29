# menuqa: validação de fotos de cardápio com um VLM

Estudo de caso de QA: um harness que mede, com um dataset rotulado e uma matriz de confusão, se um validador de fotos de cardápio baseado em VLM (modelo de visão e linguagem) é bom o bastante para entrar em produção num app de delivery. O validador recebe a foto de um prato e o nome do item, e aprova ou rejeita segundo 5 regras. A versão só é aprovada com acurácia de pelo menos 94% por imagem. Resultado real: o melhor prompt (v6, `qwen2.5vl:7b` local) chegou a 89,5% no gabarito revisado, então a versão é rejeitada. Esse é o achado do estudo.

Projeto independente de estudo. As imagens do Food-101 não são redistribuídas: os scripts baixam as fotos.

## As 5 regras

| Id | Significado |
|---|---|
| `no_text` | Sem texto, logotipo ou marca d'água sobre a foto. |
| `no_hands` | Sem partes do corpo humano (mãos, dedos, braços, rostos, pessoas), nem parciais ou ao fundo. |
| `matches_name` | A foto mostra o prato indicado pelo nome do item. |
| `real_photo` | É uma fotografia real, não ilustração, desenho ou imagem estilizada. |
| `whole_centered` | O prato é o assunto principal e está bem enquadrado. Redação relaxada: close-ups são aceitos; só reprova se boa parte do prato é cortada pela borda ou o prato fica num canto. |

Uma imagem é aprovada só se todas as regras passam.

## Arquitetura

```mermaid
flowchart LR
    H[Harness<br/>lotes de 20] -->|zip + manifest.csv| S[Serviço HTTP<br/>FastAPI]
    S --> V[Validador]
    V -->|1 chamada por imagem<br/>JSON schema| O[Ollama<br/>qwen2.5vl:7b]
    H --> R[runs/id/<br/>results.json, report.html]
```

- Validador (`src/menuqa/validator.py`, `vlm.py`): uma chamada ao Ollama por imagem, com saída restrita por JSON schema, um booleano por regra. Uma segunda chamada curta, só para as regras reprovadas, gera o motivo (limite de 60 tokens por regra reprovada).
- Serviço (`src/menuqa/service.py`): `POST /validate` recebe um zip com até 20 imagens e um `manifest.csv` (colunas `file,item_name`); valida o zip inteiro antes de processar. `POST /warmup` carrega o modelo. Processamento sequencial, pois há uma só GPU.
- Harness (`src/menuqa/harness/`): envia o conjunto em lotes de 20 e salva cada lote em `runs/<id>/batch_NNN.json`; `--resume` pula lotes já salvos. Calcula métricas geral, por categoria e por regra (precision, recall, F1), a taxa de "reprovada pelo motivo certo", compara com a run anterior, gera `report.html` e devolve exit code 0 (gate atingido) ou 1 (não atingido), pronto para CI.

## Metodologia

- Fotos: Food-101 (uso em pesquisa), 5 categorias: pizza, hambúrguer, sushi, bolo de chocolate, batata frita.
- Conjunto de teste: 5 categorias x 40 imagens = 200. Por categoria, 20 aprovadas e 4 por regra (20 reprovadas), cada imagem reprovada com exatamente um defeito.
- Conjunto de ajuste (tune), separado: 50 imagens (5 aprovadas e 1 por regra, por categoria).
- Defeitos: gerados por código para `no_text` (texto sobreposto), `whole_centered` (recorte fora do centro) e `real_photo` (filtro de cartoon); `matches_name` com o nome de outro prato pareado à foto; `no_hands` com fotos reais que contêm mãos.
- O prompt só foi ajustado no conjunto de ajuste. O conjunto de teste é rodado uma vez por versão.
- Gate: acurácia por imagem >= 94%.

### Revisão do gabarito

A pré-seleção de fotos "limpas" e "com mãos" foi rascunhada com apoio de IA (Claude, um modelo diferente do avaliado), a partir de contact sheets. Depois, o autor revisou foto a foto todas as 108 imagens cujo rótulo depende de julgamento: as 100 aprovadas do teste e 10 casos duvidosos (há sobreposição entre os dois grupos). As imagens com defeito gerado por script são rejeitadas por construção.

O autor discordou de 8 das 108 (7%): 4 pratos cortados ou fora de centro, 2 com mão ou prato errado e 2 descartadas. Elas viraram `rejected` em `labels/review.csv` e o build pôs fotos limpas não usadas nas mesmas posições, sem mexer nas outras 242 imagens. As 8 substitutas também foram revisadas.

O detalhe que interessa: o modelo tinha aprovado as 8. A primeira passada do gabarito e o modelo erraram no mesmo sentido, sendo lenientes com enquadramento. Sem a revisão humana, esses erros não apareceriam na matriz de confusão.

## Resultados

Modelo: `qwen2.5vl:7b` via Ollama, GPU RTX 2070 Super (8 GB). Conjunto de teste, 200 imagens, uma run por versão.

| Versão | Acurácia | Precision | Recall | F1 | FP | FN | Motivo certo | s/imagem |
|---|---|---|---|---|---|---|---|---|
| v2 (primeiro prompt) | 86,5% | 90,1% | 82,0% | 85,9% | 9 | 18 | 98,8% | 6,15 (~21 min) |
| v6 (após ajuste) | 90,0% | 98,8% | 81,0% | 89,0% | 1 | 19 | 100% | 2,45 (~8 min) |
| v6, gabarito revisado | 89,5% | 98,8% | 80,0% | 88,4% | 1 | 20 | 100% | 2,24 (~7,5 min) |

- "Positivo" é reprovar a imagem: FP é uma imagem boa reprovada, FN é uma imagem com defeito aprovada. "Motivo certo" é a fração das reprovações corretas em que a regra apontada é a regra realmente violada.
- Ajuste: a acurácia no conjunto de ajuste foi de 88% para 90% até a v6. Zero erros do modelo (saída inválida) na v6.
- O limite de 60 tokens por regra reprovada no texto dos motivos foi a principal alavanca para reduzir o tempo de ~6 s para ~2,5 s por imagem, junto com os ajustes de prompt entre a v2 e a v6.
- Entre as duas runs da v6, uma única imagem que não mudou (`hamburger_t_026`, com mão) passou de rejeitada para aprovada. A temperatura é 0, mas a inferência na GPU não é totalmente determinística, então diferenças de ±0,5 ponto entre runs são ruído.
- Gate: não atingido (89,5% < 94%). Versão rejeitada.

Por regra (v6, gabarito revisado):

- `real_photo`: 100% de acurácia.
- `no_text`: recall 100%.
- `no_hands`: recall 75%.
- `matches_name`: recall 100%, mas 9 alarmes falsos.
- `whole_centered`: ponto fraco (recall da regra 25%, muitos alarmes falsos). Um modelo local de 7B não julga enquadramento e recorte de forma confiável só pela redação do prompt; duas redações mais concretas pioraram o resultado no conjunto de ajuste.

Por categoria (v6, gabarito revisado), acurácia: pizza 92,5%, hambúrguer 92,5%, sushi 82,5%, bolo de chocolate 90,0%, batata frita 90,0%.

### Incidente na run final

Durante a primeira run da v6, a GPU ficou sem memória no lote 5. O harness parou, manteve os 5 lotes já salvos e `--resume` concluiu a run. Era exatamente o modo de falha previsto no desenho.

## Como reproduzir

Requisitos: Python 3.12, [Ollama](https://ollama.com), GPU com ~8 GB.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; em Linux/macOS: source .venv/bin/activate
pip install -e .[dev]

ollama pull qwen2.5vl:7b
```

1. Baixar fotos do Food-101 para `data/raw/<categoria>/`:
   `python -m menuqa.dataset.fetch` (opções: `--per-category 150`, `--category`, `--raw-dir`).
2. Gerar contact sheets para revisão: `python -m menuqa.dataset.sheets` (grava em `data/sheets/`).
3. Preencher `labels/review.csv`, com as colunas `category,raw_file,status`, por exemplo `pizza,004.jpg,clean`. `status` é `clean` (foto limpa, sem mãos nem texto, bem enquadrada), `hands` (foto real com mãos) ou `rejected` (foto descartada na revisão; o build põe outra foto limpa na posição dela sem mexer nas demais). São necessárias, por categoria, 45 `clean` e 5 `hands`.
4. Montar os conjuntos: `python -m menuqa.dataset.build` (grava `data/test`, `data/tune`, `labels/test.csv`, `labels/tune.csv`).
5. Subir o serviço: `uvicorn menuqa.service:app --port 8000`.
6. Rodar o harness:

```bash
python -m menuqa.harness.run                          # conjunto de teste completo
python -m menuqa.harness.run --category pizza         # uma categoria
python -m menuqa.harness.run --split tune             # conjunto de ajuste
python -m menuqa.harness.run --resume runs/<id>       # retomar uma run interrompida
```

Cada run grava `runs/<id>/` com `batch_NNN.json`, `results.json`, `meta.json` e `report.html` (a pasta `runs/` fica fora do git). O exit code é 0 se a acurácia >= 94% e 1 caso contrário. Se uma run parar, o comando imprime o `--resume` a usar.

Testes: `pytest`.

## Próximos passos

- Comparar VLMs pagos (Claude, Gemini) e um modelo voltado a decisão no mesmo harness.
- Uma checagem dedicada de enquadramento para `whole_centered` (visão computacional clássica ou caixas delimitadoras do modelo).
- Rodar repetidamente para medir a variância entre execuções.
- Dataset maior, com dupla revisão humana.
