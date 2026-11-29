# Validador de fotos de cardápio com VLM + automação de QA — design

Data: 2026-11-28 · Status: aprovado

## 1. Intenção e porquê

Estudo de caso para portfólio (GitHub + post no LinkedIn). Mostra como um QA valida a precisão de um sistema que usa um modelo de visão-linguagem (VLM) para aprovar ou rejeitar imagens, usando um dataset rotulado e uma matriz de confusão como critério de aprovação de versão.

Domínio escolhido: **fotos de pratos para o cardápio de um app de delivery**. O restaurante envia a foto e o nome do item; o sistema diz se a foto pode ir para o cardápio.

## 2. Objetivos

1. **Validador**: recebe uma foto e o nome do item, avalia 5 regras com um VLM local e devolve aprovado/rejeitado, com o resultado de cada regra e o motivo das regras reprovadas.
2. **Serviço**: API HTTP local em volta do validador, aceitando no máximo 20 imagens por chamada (um zip).
3. **Dataset rotulado**: ~200 imagens em 5 categorias, com rótulo por imagem e por regra.
4. **Automação de QA**: envia o dataset em lotes de 20, calcula a matriz de confusão e gera um relatório HTML com as imagens classificadas errado; aprova ou reprova a versão por um limiar.
5. Regressão completa em **~15 minutos** na máquina do autor.

Diferenciais do estudo:
- matriz de confusão **por regra**, além de por imagem e por categoria;
- métricas além da acurácia: precisão, recall e F1 da classe "rejeitada";
- histórico de execuções para comparar uma versão do validador com a anterior (o que melhorou, o que piorou);
- tempo por imagem registrado no relatório;
- testes unitários (pytest) para o cálculo das métricas e para o gerador de defeitos.

## 3. Não-objetivos (v1)

- Treinar ou ajustar um modelo.
- APIs pagas (Claude, Gemini) e o Jev (TypeSafe AI). Ficam para uma fase 2 de comparação entre modelos.
- Interface web para o usuário final, autenticação e deploy em nuvem.
- Dataset de 1000+ imagens.

## 4. Anti-objetivos (falha mesmo funcionando)

- Depender de algo pago ou de chave de API para rodar a v1.
- Rótulos "certos" que ninguém conferiu: se o gabarito estiver errado, a matriz de confusão mente.
- Regressão completa passando muito de 15 minutos.

## 5. Restrições

- Tudo gratuito e local. Máquina do autor: Windows 11, RTX 2070 Super 8 GB, 16 GB de RAM, Python 3.12.
- VLM: **Qwen2.5-VL 7B via Ollama** (`qwen2.5vl:7b`, já instalado). Medido no teste: 3,5 s/imagem só com veredictos; 6,1 s/imagem escrevendo motivo em todas as regras; a primeira chamada leva ~170 s (carga do modelo).
- Linguagem: Python + pytest.
- Dataset: imagens do Food-101 (uso para pesquisa). As imagens **não** vão para o repositório; um script baixa e gera o dataset, e o repositório guarda só os rótulos (CSV).

## 6. Abordagens consideradas

| | Abordagem | Troca | Decisão |
|---|---|---|---|
| A | Uma chamada ao VLM por imagem, todas as regras juntas, resposta em JSON com schema forçado | Rápido; o modelo pode se confundir com várias regras | **Escolhida** |
| B | Uma chamada por regra | Mais focado; ~5× mais lento (>1 h) | Não cabe nos 15 min |
| C | OCR para a regra de texto + VLM nas demais | Mais preciso em texto; tira o foco do VLM, mais uma dependência | Descartada |

Refinamento decidido após o teste de velocidade: a primeira chamada pede **só `ok` por regra**. Se alguma regra reprovar, uma **segunda chamada curta** pede o motivo apenas das regras reprovadas.

## 7. O que já está decidido

### 7.1 Regras (positivo = foto tem problema)

| id | Regra | A foto é reprovada quando |
|---|---|---|
| `no_text` | Sem texto ou marca d'água | há texto, logo ou marca d'água sobreposta |
| `no_hands` | Sem mãos ou pessoas | aparecem mãos, rostos ou pessoas |
| `matches_name` | Bate com o nome do item | o prato não é o que o nome diz |
| `real_photo` | Foto real | é ilustração, desenho ou imagem estilizada |
| `whole_centered` | Prato é o assunto principal e está bem enquadrado | o prato está cortado pela metade pela borda ou muito fora do centro (close-up que mostra o prato como assunto principal passa; decisão do autor em 2026-11-28, porque o Food-101 é majoritariamente close-up) |

Uma imagem é **aprovada** só se todas as regras passam.

### 7.2 Dataset

- 5 categorias do Food-101 (escolha do builder; ex.: pizza, hamburger, sushi, chocolate_cake, french_fries).
- 40 imagens por categoria: **20 certas + 20 erradas**, com 4 erradas por regra. Cada imagem errada tem **exatamente um** defeito, para a matriz por regra ficar limpa.
- Como as erradas são produzidas:
  - `no_text`: texto ou marca d'água colado com Pillow;
  - `matches_name`: imagem de uma categoria combinada com o nome de outra;
  - `real_photo`: filtro de cartoon/estilização;
  - `whole_centered`: recorte forte e descentralizado;
  - `no_hands`: não dá para gerar de forma confiável; selecionar fotos do Food-101 que já têm mãos ou pessoas, com revisão manual.
- As **certas** também passam por revisão manual: o Food-101 tem fotos com mãos, texto e pratos cortados. O autor confere cada imagem certa e cada imagem de `no_hands` antes de entrar no gabarito. Essa revisão humana faz parte da história do estudo.
- Revisão (decisão do assistente): um script gera folhas de contato (grade numerada de miniaturas) por categoria a partir de imagens aleatórias do Food-101; o autor anota os números das imagens limpas e das que têm mãos/pessoas. O pré-filtro é humano, não o VLM, para o dataset não ficar enviesado a favor do modelo. As imagens-base dos defeitos gerados saem só do conjunto revisado como limpo, garantindo exatamente um defeito.
- Gabarito em CSV: `arquivo, categoria, nome_item, esperado (aprovada/rejeitada), regra_violada (vazio se aprovada), origem (original/gerada), revisado_por_humano`.

### 7.3 Serviço

- `POST /validate`: recebe um zip com até 20 imagens + `manifest.csv` (`arquivo, nome_item`). Mais de 20 → erro 400.
- Resposta por imagem: `aprovada` (bool), `regras` (`ok` por regra), `motivos` (só das reprovadas), `tempo_ms`.
- Resposta geral: `versao_validador` (versão do prompt + nome do modelo), para o histórico.
- Modelo com `temperature 0`.

### 7.4 Automação de QA

- Linha de comando: rodar tudo ou só uma categoria (regressão parcial).
- Aquece o modelo antes de começar a cronometrar.
- Monta lotes de 20, zipa, envia, salva o resultado bruto de cada lote (JSON) antes de seguir; uma falha de lote não perde os anteriores.
- Calcula VP, VN, FP e FN (positivo = rejeitada), acurácia, precisão, recall e F1, no geral, por categoria e por regra.
- Relatório HTML: matrizes, métricas, tempo médio por imagem, miniaturas das imagens com FP e FN (com o que era esperado e o que o modelo disse, incluindo o motivo), comparação com a execução anterior.
- Relatórios HTML apontam para as imagens locais e ficam fora do git (decisão do assistente). Antes de publicar prints no LinkedIn, rever o uso das imagens do Food-101.
- Gate: **acurácia geral ≥ 94%** aprova a versão; abaixo disso, reprova. Código de saída 0/1 para poder plugar em CI.
- O gate mede só aprovada vs. rejeitada no nível da imagem (decisão do autor). Uma imagem com defeito rejeitada pela regra errada conta como acerto no gate; o relatório mostra à parte a taxa de "rejeitada pelo motivo certo", e a matriz por regra expõe esses casos.

### 7.5 Conjunto de ajuste e o que fazer abaixo de 94%

- Além das 200 imagens de teste, ~50 imagens de **ajuste** (10 por categoria, mesma proporção e mesmas regras de geração), sem sobreposição com as de teste.
- O prompt só pode ser ajustado olhando o conjunto de ajuste. O gate é medido sempre nas 200 de teste.
- Se o modelo continuar abaixo de 94% depois do ajuste, isso é publicado como resultado do estudo, com o relatório mostrando onde ele erra (decisão do autor).

## 8. Deixado para o builder

- Nome do repositório e estrutura de pastas.
- Framework HTTP (sugestão: FastAPI), template do HTML, gerenciador de ambiente.
- Escolha exata das 5 categorias e do texto do prompt.
- Formato do histórico de execuções.
- Como a regra "bate com o nome" pontua imagens de `matches_name` nas outras regras (devem passar nelas).
