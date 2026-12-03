# Menu photo VLM QA

[English](README.md)

Um app de delivery deixa os restaurantes enviarem uma foto para cada item do cardápio. Um modelo de visão e linguagem (VLM) confere cada foto antes de ela ir ao ar: sem texto, sem mãos, o prato certo, uma foto real e um enquadramento decente. Parece uma vitória fácil. O modelo responde rápido, e os motivos que ele dá soam certos.

Este estudo de caso faz a pergunta que uma QA precisa responder antes disso ir para produção: **é bom o bastante, e como a gente sabe?** Ele monta o validador sobre um modelo local (`qwen2.5vl:7b` no Ollama, uma GPU doméstica), coloca o validador atrás de um serviço HTTP e mede tudo com um dataset rotulado, uma matriz de confusão e um gate de release: **pelo menos 94% de acurácia por imagem e 90% de recall nas fotos ruins**.

O modelo chega a 89,5%. Esta versão não vai para produção, e o harness mostra exatamente por quê.

![execução ao vivo](docs/live.gif)

*Uma regressão real das 200 fotos de teste, lote a lote: verde é acerto, vermelho é foto ruim aprovada (FN), laranja é foto boa rejeitada (FP). Aqui as fotos estão desfocadas.*

## O problema: respostas que soam certas

Mesmo validador, duas fotos do conjunto de teste. A primeira tem um selo "PROMO -30%" colado em cima:

```json
{
  "file": "pizza/pizza_t_020.jpg",
  "approved": false,
  "rules": {"no_text": false, "no_hands": true, "matches_name": true, "real_photo": true, "whole_centered": false},
  "reasons": {
    "no_text": "The word 'PROMO -30%' is overlaid on the photo, violating the no text rule.",
    "whole_centered": "False, as the entire pizza is visible and centered in the frame."
  }
}
```

O veredito está certo: a foto é rejeitada pelo texto. Mas o modelo também reprovou `whole_centered`, e o próprio motivo dele diz que a pizza está "visível e centralizada". Quem olha só o veredito nunca vê isso.

A segunda foto foi recortada com força para um lado, e metade da pizza sumiu:

```json
{
  "file": "pizza/pizza_t_037.jpg",
  "approved": true,
  "rules": {"no_text": true, "no_hands": true, "matches_name": true, "real_photo": true, "whole_centered": true},
  "reasons": {}
}
```

Aprovada, sem nada para revisar. Uma foto cortada vai para o cardápio. Exemplos soltos como esses não provam nada, nem a favor nem contra. Só um conjunto rotulado, pontuado sempre do mesmo jeito, diz se isso acontece com 1 foto em 100 ou com 1 em 5.

## A abordagem

Cinco passos:

1. **Tornar as regras verificáveis.** Cada regra é uma pergunta de sim ou não que o modelo responde em JSON, restrito por um schema. Uma foto só é aprovada se as 5 regras passam. Uma segunda chamada curta explica só as regras que reprovaram. Isso, junto com o ajuste do prompt, baixou o tempo de 6,2 para 2,2 s por imagem.
2. **Montar um conjunto rotulado em que cada foto errada tem exatamente um defeito.** São 200 fotos do Food-101 em 5 pratos: 100 limpas e 100 com um defeito cada (20 por regra). Texto, recortes e filtro de desenho são gerados por código; as mãos vêm de fotos reais; o prato errado é uma foto real com o nome de outro item. Um defeito por foto deixa a matriz por regra limpa.
3. **Revisar o gabarito à mão.** Os defeitos gerados por código estão errados por construção. O resto depende de julgamento, então o autor revisou uma a uma todas as 108 fotos cujo rótulo depende disso, numa página de revisão que não mostrava o veredito do modelo.
4. **Ajustar num conjunto e medir em outro.** O prompt só mudou olhando para um conjunto de ajuste separado, de 50 fotos. O conjunto de teste, de 200 fotos, mede cada versão uma vez.
5. **Pôr um gate no release.** O harness envia o conjunto de teste ao serviço em lotes de 20, salva cada lote, calcula a matriz de confusão (geral, por prato e por regra) e sai com código 0 ou 1 de acordo com o gate, pronto para CI.

```mermaid
flowchart LR
    F[("Fotos do Food-101")] --> RV["Revisão humana<br/>clean / hands / rejected"]
    RV --> B["Montagem dos conjuntos<br/>+ um defeito gerado"]
    B --> T[("teste: 200<br/>ajuste: 50")]
    T --> H["Harness<br/>lotes de 20"]
    H -->|"zip + manifest.csv"| S["Serviço HTTP<br/>FastAPI"]
    S --> V["Validador"]
    V -->|"1 chamada por imagem<br/>JSON schema"| O{{"Ollama<br/>qwen2.5vl:7b"}}
    H --> M["Matriz de confusão<br/>geral, por prato, por regra"]
    M --> G{"Acurácia >= 94%<br/>e recall >= 90%?"}
    G -->|"exit 0 / 1"| CI["CI / release"]
    M --> R["report.html<br/>+ diferença da última execução"]
```

## Resultados

`qwen2.5vl:7b` via Ollama numa RTX 2070 Super (8 GB), conjunto de teste de 200 fotos, temperatura 0. Positivo = foto rejeitada: um falso positivo (FP) é uma foto boa rejeitada, um falso negativo (FN) é uma foto ruim aprovada.

| Versão | Acurácia | Precisão | Recall | F1 | FP | FN | Motivo certo | s/imagem |
|---|---|---|---|---|---|---|---|---|
| v2 (primeiro prompt) | 86,5% | 90,1% | 82,0% | 85,9% | 9 | 18 | 98,8% | 6,15 (~21 min) |
| v6 (após ajuste) | 90,0% | 98,8% | 81,0% | 89,0% | 1 | 19 | 100% | 2,45 (~8 min) |
| v6, gabarito revisado | **89,5%** | 98,8% | 80,0% | 88,4% | 1 | 20 | 100% | 2,24 (~7,5 min) |

- **Gate: reprovado** nas duas checagens: acurácia de 89,5% < 94% e recall de 80% < 90%. Esta versão não vai para produção. Com 200 fotos, o intervalo de confiança de 95% vai de 84,5% a 93,0%: até o limite de cima fica abaixo do gate, então a reprovação não é ruído.
- **A precisão é alta, o recall não.** O modelo quase nunca rejeita uma foto boa (1 em 100), mas 1 em cada 5 fotos ruins chega ao cardápio.
- **Enquadramento é a regra fraca.** `whole_centered` tem recall de 25%: 15 dos 20 erros são recortes que o modelo aprovou. Os outros 5 são fotos com mãos. Duas redações mais concretas da regra foram piores no conjunto de ajuste: um modelo de 7B não julga enquadramento de forma confiável só pelo prompt.
- **"Motivo certo" é 100%.** Quando o modelo rejeita uma foto ruim, ele sempre aponta a regra que foi quebrada de verdade. Outras regras podem reprovar junto, como na pizza acima, e é por isso que a tabela por regra mostra 28 alarmes falsos de enquadramento.
- **As execuções não se repetem perfeitamente.** Entre as duas execuções da v6, uma foto com mão que não mudou passou de rejeitada para aprovada. A temperatura é 0, mas a inferência na GPU não é totalmente determinística, então ±0,5 ponto entre execuções é ruído. Uma terceira execução deu 89,5% de novo.

O relatório HTML da execução final (métricas e matrizes de confusão, por prato e por regra; as miniaturas das fotos com erro ficaram de fora aqui):

![relatório](docs/report.png)

### Acompanhando uma execução

Enquanto a regressão roda, o harness grava `runs/<id>/live.html`. A página se atualiza sozinha a cada 3 segundos e vai se preenchendo conforme os lotes voltam: cada foto fica verde (acerto), vermelha (FN: foto ruim aprovada) ou laranja (FP: foto boa rejeitada), abaixo das métricas e da matriz de confusão parciais. `--open` abre a página no navegador; no fim, ela aponta para o relatório completo.

As células vermelhas se acumulam no fim de cada prato: é onde ficam as fotos recortadas (`whole_centered`), então a regra fraca aparece antes de qualquer tabela. No GIF do topo as fotos estão desfocadas; a página real mostra as fotos, com os motivos do modelo ao passar o mouse. Esse GIF foi remontado lote a lote a partir de uma terceira execução da v6, que deu os mesmos 89,5%.

### O gabarito também estava errado

A primeira passada de escolha das fotos limpas foi rascunhada com ajuda de IA (Claude, um modelo diferente do que está sendo testado) e aceita pelo autor. Depois, o autor revisou à mão todos os rótulos que dependem de julgamento e discordou de 8 dos 108 (7%): 3 pratos cortados ou fora do centro, 1 com mão, 1 com os dois problemas, 1 do prato errado e 2 descartadas. Elas foram trocadas por fotos limpas que ainda não tinham sido usadas, sem mexer nas outras 242 imagens, então as execuções antigas continuam comparáveis.

**O modelo tinha aprovado as 8.** O gabarito da primeira passada e o modelo eram tolerantes com a mesma coisa, o enquadramento, então esses erros ficavam invisíveis na matriz de confusão. Um gabarito errado não só adiciona ruído: ele esconde exatamente o ponto fraco que você está tentando medir.

### Incidente na execução final

Durante a primeira execução da v6, a GPU ficou sem memória no lote 5. O harness parou, manteve os 5 lotes salvos e imprimiu o comando `--resume`, que terminou a execução. Era o modo de falha previsto no desenho.

## Lições para times de QA

- **O gate olha o veredito, mas você olha as regras.** O gate usa aprovada ou rejeitada por imagem, porque é isso que o restaurante vê. A matriz por regra é o que diz o que corrigir em seguida.
- **Um defeito por foto ruim.** Se uma foto quebra duas regras, não dá para saber qual delas o modelo pegou. Defeitos gerados sobre fotos limpas revisadas dão uma matriz por regra limpa de graça.
- **Revise o gabarito às cegas.** A página de revisão escondia o veredito do modelo. As 8 correções foram todas contra o modelo; quem visse a resposta dele talvez concordasse.
- **Separe o conjunto de ajuste do de teste.** As mudanças de prompt foram julgadas só no conjunto de ajuste. Senão, a nota do teste mede o quanto você se ajustou ao teste, não o quanto o modelo é bom.
- **A acurácia esconde o custo de cada erro.** 89,5% parece perto de 94%. "1 em cada 5 fotos ruins chega ao cardápio" soa como o que é. Por isso o gate também exige 90% de recall nas fotos ruins: no máximo 1 em cada 10 pode chegar ao cardápio, porque aprovar uma foto ruim custa mais do que rejeitar uma boa. Essa checagem entrou depois da primeira análise; ela só deixa o gate mais rígido e não muda o veredito.
- **Não mude o gate depois de ver o resultado.** Baixar para 90% faria esta versão passar por ruído: a mesma versão fez 90,0% e 89,5% em duas execuções.

## Como rodar

Precisa de Python 3.12, [Ollama](https://ollama.com) e uma GPU com cerca de 8 GB. Os testes rodam sem nenhum dos dois: `pip install -e .[dev]` e `pytest`.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -e .[dev]
ollama pull qwen2.5vl:7b
```

As fotos do Food-101 não estão no repositório: um script baixa as fotos, e `labels/` guarda os rótulos revisados.

```bash
python -m menuqa.dataset.fetch --per-category 750   # fotos em data/raw/<prato>/; o review.csv usa fotos até a 706
python -m menuqa.dataset.build          # data/test, data/tune e labels/test.csv, labels/tune.csv a partir de labels/review.csv
uvicorn menuqa.service:app --port 8000  # o serviço, em outro terminal
```

```bash
python -m menuqa.harness.run                       # conjunto de teste completo, ~8 min
python -m menuqa.harness.run --open                # o mesmo, abrindo a página ao vivo
python -m menuqa.harness.run --category pizza      # um prato, ~1,5 min
python -m menuqa.harness.run --split tune          # conjunto de ajuste
python -m menuqa.harness.run --resume runs/<id>    # terminar uma execução interrompida
```

Cada execução imprime uma linha por lote e um resumo com a matriz e o gate, e grava `runs/<id>/` com cada lote bruto, `results.json`, `live.html` e `report.html`. O código de saída 0 significa que o gate passou.

![terminal](docs/demo.gif)

**Sua própria revisão:** `python -m menuqa.dataset.sheets` grava folhas de contato numeradas em `data/sheets/`. Registre cada foto em `labels/review.csv` (`category,raw_file,status`) como `clean`, `hands` ou `rejected`. Cada prato precisa de 45 `clean` e 5 `hands`. Uma foto `rejected` cede a posição dela a uma foto limpa não usada, sem mexer nas outras.

## Avaliação

| Métrica | O que mede |
|---|---|
| Acurácia | Fotos com o veredito certo (aprovada ou rejeitada). O gate: pelo menos 94%. Vem com o intervalo de confiança de 95% (Wilson), porque 200 fotos são uma amostra |
| Precisão | Das fotos rejeitadas, quantas tinham defeito de verdade |
| Recall | Das fotos com defeito, quantas foram rejeitadas. O gate: pelo menos 90% |
| F1 | Equilíbrio entre precisão e recall |
| Motivo certo | Das fotos ruins rejeitadas corretamente, quantas apontaram a regra quebrada de verdade |
| Por regra | A mesma matriz para cada regra, comparada com o único defeito de cada foto |
| Erros | Saída inválida do modelo ou falha do serviço; contam como resposta errada, nunca são ignorados |
| s/imagem | Tempo do modelo por foto, sem o aquecimento |

Cada execução é comparada com a anterior do mesmo conjunto: variação de acurácia por prato e por regra, e as fotos que foram corrigidas ou que pioraram.

## Decisões de design

- **Tudo local e gratuito.** Uma GPU doméstica, sem chave de API. Os modelos pagos são a próxima comparação, no mesmo harness.
- **Uma chamada por imagem com as 5 regras.** Uma chamada por regra seria cerca de 5 vezes mais lenta e não caberia numa regressão de 15 minutos.
- **Motivo só das regras reprovadas.** Pedir motivo em todas as regras quase dobrava o tempo (de 3,5 para 6,1 s por imagem). Uma segunda chamada curta, limitada a 60 tokens por regra reprovada, deixa os motivos só onde eles são necessários.
- **O serviço valida o zip inteiro antes de chamar o modelo.** Um lote ruim (mais de 20 fotos, sem manifest, imagem corrompida) vira um erro 400 antes de gastar qualquer tempo de GPU.
- **Cada lote é salvo antes do próximo.** Uma queda perde no máximo um lote, e o `--resume` se recusa a misturar lotes de versões diferentes do validador.
- **Temperatura 0 e JSON schema.** Respostas em texto livre precisariam de parsing e falhariam de jeitos novos.

## Estrutura do projeto

```
src/menuqa/                  regras, cliente do Ollama, validador, serviço HTTP
src/menuqa/dataset/          download do Food-101, folhas de contato, geradores de defeito, montagem dos conjuntos
src/menuqa/harness/          lotes, métricas, histórico de execuções, página ao vivo, relatório HTML, CLI
labels/                      review.csv (revisão humana), test.csv, tune.csv
docs/superpowers/            spec de design e plano de implementação
tests/                       pytest (sem rede, sem GPU; o modelo e o serviço são simulados)
```

Testes: `pytest`. O CI roda os testes a cada push.

## Licença

MIT. As fotos do Food-101 não são redistribuídas; elas são baixadas para uso em pesquisa.
