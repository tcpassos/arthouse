# arthouse — passagem de bastão

Estado em 28 de dezembro de 2026 (versão 0.28.0). Este arquivo resume o projeto, o que foi feito, o que
falta e o que é preciso para continuar em outra máquina ou em outra sessão.

## 1. O que é

O **arthouse** transforma uma conversa num pedido de imagem: você descreve a cena em
linguagem comum, o agente do chat imagina a cena e escreve o prompt, e o arthouse entrega
o que o agente não consegue sozinho. Desde a 0.8.0 faz também vídeo.

Tem dois usos. Como **plugin do Claude Code**, e como o motor do **chat que desenha**
da imagem `tcpassos/comfyui-cloud-chat` (seção 6), onde um LLM local o chama por HTTP.
As partes:

- um **servidor MCP** em Python (stdio ou HTTP), com as ferramentas do agente (a lista está no `README.md`);
- as **skills**: `generate-image` (do pedido à imagem), `generate-video` (vídeo a partir
  de uma imagem), `setup-environment` (conectar o arthouse a um ComfyUI que já existe,
  local ou por endereço; criar pod é do plugin [comfyforge-plugin](https://github.com/tcpassos/comfyforge-plugin)), e `civitai` e `huggingface` (buscar arquivos nesses sites);
- os **pacotes de modelo** em `models/`: `anima`, `krea2` (imagem), `wan22` (vídeo) e
  `video` (acabamento de vídeo).

Nasceu do `anima-orchestrator`, um pipeline multiagente com FastAPI, SvelteKit e LLMs
locais, que ficou rígido. Esse repositório antigo **não foi alterado** e continua sendo
a fonte das regras de pose e de roupa.

### Decisões de desenho já tomadas

- Python. Um único servidor MCP, que não depende de nenhum outro servidor MCP.
- Desenho enxuto: uma regra mora no texto do guia; só vira código se o agente errar
  nela na prática. Não há montador de prompt em código.
- Poucas ferramentas, porque cada uma ocupa contexto do agente.
- Outro modelo de imagem é outra pasta em `models/`. As tags do Danbooru ficam num
  servidor à parte, o `mcp-danbooru`, registrado pelo plugin ao lado do
  arthouse. Nenhuma ferramenta do arthouse tem nome de modelo nem conhece tags.
- Editar uma imagem pronta é do arthouse, e não de plugins de terceiros (decisão revista
  em dezembro de 2026, ver passo 27): `inpaint`, `redraw` e `upscale` (depois vieram
  `expand`, `cutout` e `instruct`) são operações que o pacote do modelo declara, todas pela ferramenta `edit`. ControlNet é um eixo à
  parte (igual aos LoRAs), e não uma operação: o pacote declara `controls`, e o
  `render` recebe `control` (ver passo 28).

## 2. Onde está cada coisa

| Repositório | Caminho nesta máquina | Remoto | Estado |
|---|---|---|---|
| **arthouse** | `C:\dev\arthouse` | github.com/tcpassos/arthouse (público, MIT) | `main`, tag `v0.28.0`; o motor |
| mcp-danbooru (até a 0.1.0, mcp-danbooru-characters) | `C:\dev\mcp-danbooru-characters` | github.com/tcpassos/mcp-danbooru | `main`, fixado pela tag `v0.8.0`; `master` congelada na 0.1.0 para as imagens até a 0.18.1; tags e personagens do Danbooru |
| anima-orchestrator | `C:\dev\anima-orchestrator` | github.com/tcpassos/anima-orchestrator | intocado |
| comfyforge | `C:\dev\comfyforge` | github.com/tcpassos/comfyforge (privado) | `main`; CLI e site comfyforge.app (o push publica o site); o cartão do chat lê `models/index.json` do arthouse na `ARTHOUSE_VERSION` de `web/src/lib/chatRelease.ts` (hoje `v0.28.0`) |
| comfyui-docker | `C:\dev\comfyui-docker` | github.com/tcpassos/comfyui-docker | `master`; a imagem base do ComfyUI na nuvem. Até a 0.24.0, a pasta `chat/` tinha as imagens do chat |
| arthouse-chat | `C:\dev\arthouse-chat` | github.com/tcpassos/arthouse-chat (público, MIT) | `main`; a imagem do chat no pod (`comfyui-cloud-chat`, sobre uma versão fixa da base) e, em `lite/`, só o chat para o PC (`arthouse-chat`). O site lê `presets/` direto da `main` |
| comfyforge-plugin | — | github.com/tcpassos/comfyforge-plugin (público) | plugin de agente que sobe um pod com os pacotes escolhidos de `models/index.json`; `DEFAULT_REF` em `catalog.mjs` |
| mcp-canvas | `C:\dev\mcp-canvas` | github.com/tcpassos/mcp-canvas | a página de pintar e desenhar no chat; o arthouse a fixa por commit no `pyproject.toml` |
| mcp-media | `C:\dev\mcp-media` | github.com/tcpassos/mcp-media | `main`; o player de vídeo (`play_video`), a comparação (`compare_images`) e a galeria (`show_images`) no chat; o arthouse o fixa por commit no `pyproject.toml` |

Ao subir a versão do arthouse, propagar à mão: a tag da imagem do chat no Docker Hub
(construir ou re-etiquetar); no `arthouse-chat`, `ARTHOUSE_REF` e `DANBOORU_REF` nos dois
Dockerfiles, `BASE_IMAGE` no da raiz, o padrão de `DANBOORU_REF` em `install-apps.sh`, as duas
imagens de `lite/compose.yaml` e `README.md`; no `comfyui-docker`, a
versão no `README.md` e a `ARTHOUSE_REF` do `ci.yml`; no comfyforge, `web/src/lib/chatRelease.ts`
e `web/.env.example`; no comfyforge-plugin, a `DEFAULT_REF` do `catalog.mjs`, a imagem do
`SKILL.md` e a versão do plugin; e o template do chat no Runpod (`npm run runpod-template` no
comfyforge, seção 4).

### Estrutura do arthouse

```
.claude-plugin/plugin.json, marketplace.json   manifesto do plugin (versão 0.28.0)
.mcp.json                                      registra o arthouse, o mcp-danbooru, o civitai e o huggingface
skills/generate-image/SKILL.md                 ciclo: pedido, ficha da cena, prompt, render, correção
skills/generate-video/SKILL.md                 vídeo: qual caminho, o primeiro get_guide, arquivos que faltam
src/arthouse/guides/video/                      vídeo clipe por clipe e cenas; o get_guide o dá com cada pacote de vídeo
src/arthouse/guides/image/references/           direção de arte por assunto (direction.py), igual para todo modelo de imagem; experimental fica desligada (ARTHOUSE_DIRECTION)
skills/setup-environment/                      SKILL.md, local.md, troubleshooting.md
skills/civitai/, skills/huggingface/           busca de LoRAs e modelos pelos servidores MCP dos sites
models/anima/                                  model.yaml, guide.md, generate.json, comfyforge.json
models/krea2/                                  o mesmo, mais comfyforge.turbo_nvfp4.json (a outra variante)
models/wan22/, models/ltx25/, models/video/    pacotes só de workflows (`operations:`), rodados por `run_workflow`
models/h3/, models/h3_ref/                     vídeo com som do MiniMax H3; o h3_ref parte das imagens dos elementos
models/voice/                                  extra de vídeo: cria uma voz e fala linhas com ela
models/angles/                                 extra de imagem (outro ângulo do lugar), também por `run_workflow`
models/index.json                              catálogo dos pacotes, gerado por `python -m arthouse.catalog`
src/arthouse/                                     server.py, http.py, settings.py, modelpkg.py, catalog.py,
                                               connection.py, install.py, choices.py, images.py,
                                               imports.py, jobs.py, nodes.py, profiles.py, sources.py, video.py,
                                               scenes.py e scene_server.py (cena e editor), finishing.py,
                                               elements*.py (elementos e a página deles), i18n.py,
                                               lora_layout.py (LoRA do Anima no 2.9B), comfy_paths.py
src/arthouse/locales/                             textos das páginas por idioma (en, pt-BR)
src/arthouse/render/                              slots.py, client.py, generate.py, library.py, edit.py,
                                               control.py, pnginfo.py, workflow.py, readtext.py (o que o modelo leu)
src/arthouse/canvas.py                            máscara, desenho e foto vindos do chat (a página é o mcp-canvas)
tests/                                         1650 testes (`uv run python -m pytest`)
data/                                          ignorado pelo git (imagens, datasets, cópias)
```

### As ferramentas principais (a lista inteira está no `README.md`)

| Ferramenta | Para quê |
|---|---|
| `get_guide` | Ponto de partida: guia do modelo, tamanhos, parâmetros, tipos de tag |
| `render` | Gera a imagem; devolve caminho, seed e prévia |
| `run_workflow` | Roda um workflow de vídeo que o `get_guide` lista (clipe a partir de imagem, continuar, cortar, juntar, suavizar, ampliar) |
| `get_generation` | Retoma um render demorado ou reabre uma geração antiga |
| `sketch` | Abre no chat uma folha em branco com caneta; o `render` segue o desenho pelo `control` |
| `edit_pose` | Abre no chat um boneco 3D para o usuário pôr na pose, já na pose das pessoas de uma imagem quando recebe uma; o `edit` com `instruct` refaz a imagem na pose nova e o `render` segue a pose pelo `control` |
| `import_image` | Traz uma imagem que o arthouse não fez, para o `edit` mudar ou o `render` seguir: a foto anexada no chat (`attachment`), um arquivo do computador do usuário (`path`, só por stdio) ou uma imagem online, pelo link. Sem página |
| `ask_for_image` | Mostra uma página no chat onde o usuário escolhe, cola ou arrasta uma foto, quando o `import_image` não alcança a imagem |
| `edit` | Muda uma imagem pronta com o modelo que a fez: `inpaint`, `redraw`, `upscale`, `expand` (mais larga ou mais alta), `cutout` (fundo transparente) ou `instruct` (mudança por instrução escrita) |
| `mark_area` | Mostra a imagem no chat com um pincel, para o usuário pintar a área do `inpaint` |
| `list_generations` | Lista as gerações gravadas, com busca |
| `list_library` | Lista o que o ComfyUI tem instalado (modelos, LoRAs) |
| `install_file` | Baixa um `.safetensors` por link (Hugging Face ou Civitai), depois de conferir que é da família do modelo do pacote |
| `install_package` | Instala os modelos e custom nodes que faltam de um pacote; descreve primeiro e roda em segundo plano com `confirm` |
| `install_node` | Instala um custom node por repositório https e reinicia o ComfyUI quando ele está ocioso; descreve primeiro, roda com `confirm` |
| `use_file` | Troca o modelo ou o LoRA usado nos próximos renders |
| `check_environment` | Pacote carrega? ComfyUI responde? Nós instalados? Qual variante está em uso? Aceita `wait_seconds` |
| `connect` | Troca o ComfyUI em uso, sem reiniciar o servidor |

A página do pincel e do desenho é um MCP App (`ui://arthouse/canvas`). Ela vem do pacote
[mcp-canvas](https://github.com/tcpassos/mcp-canvas), uma dependência do arthouse, e tem
quatro ferramentas só dela, que o chat esconde do agente: `canvas_image`, `save_mask`,
`save_sketch` e `save_picture`.

`get_guide`, `render`, `check_environment`, `list_library`, `install_file`, `use_file`,
`install_package`, `sketch` e `import_image` aceitam `package`, o nome do pacote. Só é preciso quando o ComfyUI tem arquivos de mais
de um pacote (passo 24).

### Variáveis de ambiente

`ARTHOUSE_COMFYUI_URL` (padrão `http://127.0.0.1:8188`), `ARTHOUSE_COMFYUI_AUTH` (valor do
cabeçalho Authorization; só é enviado por HTTPS ou para a própria máquina),
`ARTHOUSE_MODELS_DIR`, `ARTHOUSE_DATA_DIR`,
`ARTHOUSE_RENDER_WAIT` (padrão 100 segundos), `ARTHOUSE_COMFYUI_MODELS_DIR` e
`ARTHOUSE_COMFYUI_OUTPUT_DIR` (pastas `models` e `output` do ComfyUI, quando o arthouse está
no mesmo disco). A lista completa, com as do HTTP, da instalação e do reinício do
ComfyUI (`ARTHOUSE_COMFYUI_RESTART`), está na seção Configuration do README.

## 3. Para continuar em outra máquina

1. **Clonar o arthouse**: `git clone https://github.com/tcpassos/arthouse.git`.
2. Clonar o `comfyui-docker` e o `comfyforge` se for mexer na imagem ou no site. Não há
   nada sem commit em nenhum deles.
3. Na máquina nova: Python 3.12+, `uv`, Node (para `npx comfyforge`) e o Claude Code.
4. Instalar dependências e rodar os testes:
   ```
   uv sync --extra dev
   uv run python -m pytest
   ```
5. Instalar o plugin a partir da pasta:
   ```
   claude plugin marketplace add <caminho do arthouse>
   claude plugin install arthouse@arthouse
   ```
   Depois de mudar arquivos do plugin: subir a versão em `plugin.json`, `pyproject.toml`
   e `src/arthouse/__init__.py`, e rodar `claude plugin marketplace update arthouse` e
   `claude plugin update arthouse@arthouse`. Sessões abertas precisam ser reiniciadas.
6. Instalar o plugin do Runpod e fazer login pelo `/mcp`:
   ```
   claude plugin marketplace add runpod/runpod-plugins-official
   claude plugin install runpod@runpod
   ```
7. **Não abrir a sessão de teste na pasta do arthouse.** Lá o servidor MCP carrega duas
   vezes (pelo plugin e pelo `.mcp.json` do projeto).

### O que não viaja com o git

Tudo em `C:\dev\arthouse\data\`:

- `datasets/danbooru-tags-2024-sfw` (0,5 GB) e `datasets/danbooru-tags-2024-full`
  (1,8 GB): cópias do dataset CC0 `isek-ai/danbooru-tags-2024` do Hugging Face. Dá para
  baixar de novo; só são necessários para regenerar `characters.json`.
- imagens dos testes, cópias de segurança das fichas e registros.

As imagens geradas pelo plugin instalado ficam em
`C:\Users\tcpas\.claude\plugins\data\arthouse-arthouse\images\`.

## 4. Recursos externos em aberto

- **Pods do Runpod**: nenhum em aberto. O pod `gpuhtoqr5e6hcw` (`arthouse-anima`) e o pod
  de teste do chat (`3ctbupfv6hspgc`) já não existem.
- **Templates públicos do Runpod**: `9q2fj7ovm4` ("ComfyUI One-Click Deploy", imagem
  `tcpassos/comfyui-cloud:cu130`, volume de 50 GB) e `ga9y5isj3z` ("ComfyUI One-Click
  Deploy with Chat", imagem `tcpassos/comfyui-cloud-chat:0.28.1`, portas 8080 e 8188,
  `ARTHOUSE_REF=v0.28.0`, `CONFIG_URL` no config do Anima da mesma tag, sem
  `ARTHOUSE_MODEL`, disco do contêiner de 40 GB e volume de 60 GB). O volume fica em
  60 GB por decisão do Tiago de 13/12; o texto do template avisa que vídeo (`wan22` ou `ltx25`,
  cerca de 40 GB cada) pede um pod com 110 GB, e os dois juntos cerca de 150 GB.
  Regravado para a 0.28.0 no lançamento (item 87; a imagem do chat passou à 0.28.1 no mesmo dia), sem as variáveis
  `LLM_*` e `MMPROJ_*`: o LLM vem do bloco `chat` do config, ou do padrão da imagem
  (Qwen4-35B-A3B de 3 bits, `LLM_PARALLEL` 2, `LLM_CTX` 98304). Também sem
  `COMFYUI_TOKEN` nem senha no env. Os dois templates ficam declarados em
  `scripts/runpod-template.ts` do comfyforge: `npm run runpod-template` mostra o que mudaria e
  `npm run runpod-template -- --apply` grava pela API REST v2 (pede `RUNPOD_API_KEY`; na
  nuvem, um valor qualquer e `NODE_USE_ENV_PROXY=1`). O GraphQL do Runpod sai do ar no começo
  de 2027, e a v2 lê o README do template mas não o grava. Por isso o comando só avisa quando
  o texto publicado difere do repositório, e a troca é feita à mão no console
  (https://www.console.runpod.io/user/templates): o do chat vem de `TEMPLATE_README.md` do
  `arthouse-chat`, que não cita versão para mudar pouco, e o outro, de `RUNPOD_README.md` do
  comfyforge.
- **Pod criado para uso do dono**: os templates públicos não trazem chaves, então copiar
  só as variáveis deles deixa o pod sem acesso à conta do Civitai e do Hugging Face.
  Um pod que o dono pede para usar leva, além das variáveis do template,
  `CIVITAI_TOKEN={{ RUNPOD_SECRET_CIVITAI_TOKEN }}`
  e `HF_TOKEN={{ RUNPOD_SECRET_HF_TOKEN }}` (até a 0.25.0, também
  `CIVITAI_ACCOUNT_LEVEL=true`; depois dela, o nível da conta vale sempre com o token). São
  referências aos secrets da conta do Runpod, nunca os valores. Sem elas o servidor do
  Civitai consulta no nível padrão do site e responde "image not found" para imagens
  acima desse nível (visto em 11 de dezembro no pod `m22ug6p6tufjak`, já encerrado).
  Pod de teste da sessão continua sem chaves.
- **Docker Hub** (28/12/2026: a 0.28.0 de `comfyui-cloud`, `comfyui-cloud-chat`, `arthouse-chat`
  e `arthouse` traz o ComfyUI v0.50.0 nas duas primeiras, que têm também a 0.28.1, sem
  `--disable-smart-memory`; abaixo, o estado de 14/12):
  - `tcpassos/comfyui-cloud`: `latest` e `cu130` (mesma imagem, ComfyUI v0.47.1, refeitas
    em 14/12 com a tela de login da 8188), `bake-v1` (ComfyUI v0.47.1, de 2/12) e `cu128` (aposentada
    em 14/12: congelada com ComfyUI v0.21.1, de maio, sem novas construções).
  - `tcpassos/comfyui-cloud-chat`: `0.16.0` (17/12, páginas do arthouse mandam mensagem ao
    chat sem o diálogo "Confirm Prompt from Embed"; sobre a base de 14/12), `0.15.0` (16/12, regras do chat: página na tela é
    mostrada e `needs_yes` espera o sim; sobre a base de 14/12), `0.14.0` (15/12, anexo do chat para o arthouse, páginas
    sem o diálogo "Tool call", regras do chat para `next`; sobre a base de 14/12), `0.12.0`
    (14/12, com a tela de login da 8188, a linha de progresso e a compactação em 65%), `0.11.0` e `0.10.0`, construídas do
    `chat/Dockerfile` da master, mas com o `llama-server` copiado da anterior em vez de
    compilado (mesmo `LLAMA_CPP_REF` e `CUDA_ARCHS`; o mesmo binário, copiado). `0.9.0` é a mesma
    imagem da `0.9.0-rc1`, só re-etiquetada. A construção completa, com cerca de 2 h de
    compilação do llama-server, não foi refeita para a 0.9.0 nem para a 0.10.0. Ficam também `0.8.0` (= `0.8.0-rc1`),
    `0.7.0` e as `0.3.2` a `0.3.8`, de quando o projeto se chamava easel.
  - `tcpassos/easel-stack`: aposentado. Guarda as versões do chat até 0.3.1 e as tags de
    teste `0.3.2-rc1` a `rc4`.
- **Configs publicadas no comfyforge.app**: `https://api.comfyforge.app/c/hKaefp.json` e
  `https://api.comfyforge.app/c/yT9CE0.json` (Anima + Krea 2 nvfp4, expiram em 5 de
  janeiro de 2027); `tWL-OZ` e `hI4KeM` (só o Anima, expiram em 30 de dezembro de 2026).
- **Saldo do Runpod**: pré-pago, cerca de US$ 8,77 em 14 de dezembro.

## 5. O que foi feito, em ordem

1. Plano e três revisões por agentes independentes (arquitetura, contrato de modelo,
   léxico de tags).
2. Servidor MCP com render de ponta a ponta: slots, cliente HTTP do ComfyUI, gerações
   gravadas em JSON com prompt, seed e ficha da cena.
3. Separação do `anima-orchestrator` para o repositório `arthouse`.
4. Migração para a versão 2 do SDK de MCP (`MCPServer`).
5. Primeiro render real num pod do Runpod. Achados: a imagem `comfyui-cloud` não
   iniciava (entrypoint com CRLF); o formato de prompt herdado do pipeline antigo
   dividia a imagem em dois quadros.
6. Guia do Anima reescrito a partir dos renders: cada personagem é citado e descrito
   **uma única vez**, com aparência e ação na mesma frase.
7. Workflow mínimo do Anima só com nós nativos; Anima-Turbo como padrão (10 passos,
   CFG 1, `er_sde`).
8. Skill `setup-environment`, ferramenta `connect`, bloco de requisitos no `model.yaml`.
9. Plugin instalável; correção do `.mcp.json` (a forma `${VAR:-padrão}` não é
   substituída para plugins).
10. Duas rodadas de teste com agentes sem dicas: cinco cenas geradas, incluindo uma com
    três personagens e uma com um mecha. As correções de cada rodada foram aplicadas.
11. Ferramentas de tags sobre o índice Danbooru (32 mil tags).
12. Taxonomia refeita por subseção da wiki do Danbooru: tipo `appearance`, marca
    `explicit` separada do tipo, 3.005 tags.
13. Fichas de 6.026 personagens (`characters.json`): 5.825 calculadas do dataset do
    Hugging Face e 201 pela API do Danbooru.
14. No `comfyforge`: `init` totalmente não interativo e comando `publish` (v1.3.0).
15. Imagem do chat (Open WebUI + llama-server + arthouse + mcp-danbooru + ComfyUI) e o
    template do Runpod, publicados como `easel-stack` até a versão 0.3.1.
16. Modo HTTP do servidor MCP, com token e imagens servidas por URL assinada;
    ferramentas `list_library`, `install_file`, `use_file` e `list_generations`.
17. `install_file` confere a família do modelo pelos pesos (nome e formato dos
    tensores, sem depender do prefixo com que o arquivo foi salvo), lê o cabeçalho
    antes de baixar e aceita o link da página de uma versão no Civitai.
18. Busca no Civitai e no Hugging Face como **integrações** da imagem do chat
    (`chat/integrations/` no `comfyui-docker`), só leitura; as seções de busca saíram
    da skill do arthouse. As sugestões da tela inicial do chat vêm de `suggestions` no
    `model.yaml`.
19. Em 2 de dezembro de 2026: a imagem do chat passou a se chamar
    `tcpassos/comfyui-cloud-chat` (pasta `chat/`), o template virou "ComfyUI One-Click
    Deploy + Chat" com a porta 8188 aberta, a compactação de contexto do Open WebUI foi
    ligada em 75% de `LLM_CTX`, e o ComfyUI da imagem base subiu de v0.21.1 para
    v0.47.1. A versão antiga supunha 28 blocos no Anima, e um fine-tune de 40 blocos
    gerava ruído; por isso o arthouse 0.3.1 deixou de recusar a "variante maior". Os
    tamanhos do Anima ganharam nomes em inglês (`portrait`, `landscape`, `square`,
    `tall`, `wide`).
20. Em 3 de dezembro de 2026 (arthouse 0.3.2): as integrações do Civitai e do Hugging
    Face saíram de `chat/integrations/` e vieram para o arthouse, como `skills/civitai/` e
    `skills/huggingface/` mais os dois servidores no `.mcp.json`, com o token do
    ambiente no cabeçalho. O plugin passa a ter a busca, e a imagem do chat lê as
    mesmas pastas do arthouse instalado em `ARTHOUSE_REF`. No plugin não há lista de
    ferramentas permitidas: os servidores expõem também as de escrita.

21. **Recursos do Civitai na imagem** (arthouse 0.3.3). O PNG ganha um bloco de texto
    `parameters` no formato do Automatic1111, terminado em `Civitai resources: [...]`,
    que é de onde o Civitai tira os recursos vinculados (o grafo do ComfyUI só tem nomes
    de arquivo). O id da versão vem de dois lugares: `sources.json` na pasta de dados,
    gravado pelo `install_file` quando o link é do Civitai, e `civitai_versions` no
    `model.yaml`, para o modelo padrão do pacote. Um arquivo que já estava no disco é
    reconhecido pelo SHA-256: o `sources.identify` lê o arquivo durante o render, consulta
    `civitai.com/api/v1/model-versions/by-hash/` e grava a resposta (também o "não
    encontrado") no mesmo `sources.json`; o render espera essa consulta por até 5
    segundos depois de pronto. Só com `ARTHOUSE_COMFYUI_MODELS_DIR`. O bloco vai na cópia do arthouse e, com
    `ARTHOUSE_COMFYUI_OUTPUT_DIR`, também no arquivo que o ComfyUI salvou em `output`. Não
    se grava bloco `workflow`: com ele o ComfyUI deixaria de abrir a imagem pelo grafo.
    Código em `src/arthouse/render/pnginfo.py` e `src/arthouse/sources.py`. Falta conferir num
    pod que o download pelo chat mantém o bloco e que o Civitai mostra os recursos.

22. **Busca no Civitai pelo servidor oficial rodando localmente** (arthouse 0.3.4). O
    servidor hospedado (`mcp.civitai.com`) sempre responde com o nível público e, numa
    consulta por id, devolve a imagem sem o prompt. O plugin passa a iniciar com `node`
    o arquivo `vendor/civitai-mcp-server.mjs`, gerado do fork
    `tcpassos/civitai-mcp-server` (tag `v0.2.0-easel.3`; a `.3` faz o `get_image` listar o checkpoint e os LoRAs
    que a página da imagem mostra, com token), que acrescenta quatro coisas:
    `LOCAL_USER_BROWSING_LEVEL` (o nível de navegação da conta dona da chave, sem o
    cabeçalho `cf-ipcountry` que só o Cloudflare põe), `flatMeta` nas consultas de
    imagem, `CIVITAI_BROWSE_ONLY` (só as 7 ferramentas de leitura) e chave vazia
    tratada como ausente. Usa-se `node` e não `npx` porque no Windows o `npx` é um
    `.cmd`, que um cliente não inicia sem shell. Na imagem do chat o mesmo arquivo roda
    em HTTP na porta 8767, e segue sempre o nível da conta (até a 0.25.0, só com
    `CIVITAI_ACCOUNT_LEVEL=true`).
    As correções ainda não foram propostas ao Civitai; se forem aceitas, o fork some.

23. **Pacote do Krea 2 e variantes** (arthouse 0.3.5). `models/krea2/` é o segundo pacote:
    prompt em linguagem comum, texto na imagem, LoRAs de estilo. Um pacote pode nomear
    mais de um arquivo do seu modelo em `variants:` no `model.yaml`; cada variante leva
    o nome do sufixo do arquivo (`turbo_fp8_scaled`, `turbo_nvfp4`) e guarda só o que
    difere: params, requisitos e a lista de downloads. A variante em uso é, nesta
    ordem: o arquivo que o render ou o `use_file` nomeia, a primeira cujo arquivo o
    ComfyUI lista, a primeira declarada. O `models/index.json` publica as variantes.
    Medido numa RTX A6000: 13,9 a 15,3 GB de VRAM por render com o fp8.

24. **O modelo de imagem vem do que o ComfyUI tem; `ARTHOUSE_MODEL` não existe mais.** O
    arthouse carrega todos os pacotes e considera disponível aquele de que o ComfyUI lista
    algum arquivo. Com um só disponível, nada muda para quem chama. Com vários, o
    `get_guide` devolve a lista e o `render` recusa sem `package`: o LLM escolhe pelo
    pedido (regra na skill `generate-image`). Na imagem do chat (0.3.6) há uma entrada
    só no Open WebUI, com prompts iniciais genéricos. Código em `server.py`
    (`available`, `resolve`, `PackageChoice`); teste de ponta a ponta em
    `tests/test_packages_stdio.py`.

25. **comfyforge: vários pacotes e variantes no cartão do chat.** O cartão marca um ou
    mais pacotes, e um pacote com variantes pergunta qual arquivo instalar, pelo nome do
    arquivo. Os arquivos entram nas listas como a união dos pacotes marcados, com
    identidade por pasta e nome de arquivo (`web/src/lib/chatFiles.ts`, testes em
    `tests/chatFiles.test.ts`). A VRAM estimada é a do LLM mais a do maior modelo. Não
    existe config "combinado" escrito à mão: quem junta é o comfyforge.

26. **Testes em pod de 5 e 6 de dezembro** (RTX A6000, imagem 0.3.6):
    - Krea 2 nvfp4 sozinho, com arthouse `main`: detectado sem variável, render pelo chat.
    - O template público como está (Anima, `v0.3.5`): idem.
    - Anima e Krea 2 juntos, com config publicado pelo comfyforge: pedido de anime foi
      para o Anima e pedido de foto para o Krea 2; "use o Krea 2" foi respeitado; "três
      estilos" usou os dois; pedido vago ("faça um gato") gerou perguntas, sem render.
    - Sem `--disable-smart-memory`: mesma sequência de 10 renders alternando os modelos
      levou 109 a 112 s contra 104 s com a flag, e o ComfyUI segurou 5 a 11 GB de VRAM a
      mais. A flag ficou, sem testar vídeo, que é o motivo original dela. **Revisto em
      28/12** (A40, ComfyUI v0.50.0): alternar modelos segue igual, mas repetir o mesmo
      modelo cai de 10 a 11 s para 2,4 s (Anima) e de 27 a 29 s para 11 s (Krea 2) sem a
      flag. Ver a issue comfyui-docker 66.
    - Krea 2 nvfp4 em 2048x2048: 53 s por render contra 15 s em 1024x1024 e 21 s em
      1792x1024, cerca de 8,5 GB de VRAM além do LLM, composição coerente. Virou o
      tamanho `large` do pacote. O fp8 não foi medido nesse tamanho.

27. **Editar uma imagem pronta** (versão 0.3.7).
    - O pacote declara `inpaint`, `redraw` e `upscale` em `operations`, ao lado de
      `generate`. Nenhuma tem workflow próprio: são montadas sobre o grafo de
      `generate` com nós do núcleo do ComfyUI (`src/arthouse/render/edit.py`), nos pontos
      que `anchors` aponta. O padrão de `anchors` serve a um workflow com um KSampler,
      um VAEDecode e um SaveImage; a carga do pacote falha se não servir.
    - Uma ferramenta, `edit(generation_id, operation, prompt?, seed?, strength?,
      params?)`. A geração nova guarda `operation`, `source_id`, `strength` e, no
      inpaint, uma cópia da máscara.
    - A máscara é pintada no chat, numa página MCP App (`mark_area`). O Open WebUI
      0.13.5 mostra a página sem plugin; ele pede uma confirmação ao salvar a área.
      A página manda os traços como texto, e o arthouse desenha a máscara.
    - Inpaint sem emenda: máscara com borda suave (crescer 16, desfocar 16 numa imagem
      de 896 px) mais `DifferentialDiffusion`. Medido em pod, com Anima e Krea 2 nvfp4.
    - Medido em pod (RTX A6000, 7 de dezembro), com Anima e Krea 2 nvfp4, chamando
      as ferramentas direto e depois pelo chat com o LLM local: `redraw` em 0,4, 0,6
      e 0,8 mantém a composição e muda cada vez mais os detalhes (0,6 ficou o
      padrão); `upscale` de 0,15 a 0,5 sempre ganha nitidez, e quanto mais alto mais
      mexe em coisas pequenas, como a cor de um olho (0,2 ficou o padrão; mesmo aí o
      rosto muda um pouco); `inpaint` sem emenda. Pelo chat, o LLM chamou `mark_area`,
      `edit` com `inpaint` e `edit` com `upscale` na hora certa.
    - **Não testado:** um cliente local de verdade (Claude Desktop) e a página do
      pincel num celular real (só em emulação).
    - Avaliado e deixado de fora: trocar o chat pelo painel do `artokun/comfyui-mcp`
      com o LLM do pod. Em teste, gerou bem, mas não entregou inpaint nem upscale com
      o LLM local.

28. **Seguir uma imagem pronta (ControlNet), passo 1** (versão 0.3.7).
    - O pacote declara `controls`. Cada um tem o arquivo (`folder`, `file`), a força
      padrão e um pedaço de workflow (`nodes`) que o arthouse põe no fio do modelo só no
      render que pede (`src/arthouse/render/control.py`). Em `nodes`, `$model`, `$image`,
      `$file` e `$strength` são preenchidos pelo arthouse; a saída do último nó ocupa o
      lugar do fio. Sem `control`, o grafo não muda.
    - `render(..., control={"generation_id", "strength"?, "kind"?})`. O arthouse recorta a
      imagem seguida para o tamanho do render e a envia; sem `size`, usa o tamanho
      dela. A geração guarda `control`. Se o arquivo não está no ComfyUI, o erro diz
      qual é antes de enviar qualquer coisa; `check_environment` lista o arquivo em
      `weights` (com o link) e os nós que faltarem em `controls_unavailable`.
    - Anima tem `lines`: `LoadImage → Canny → AnimaLLLiteApply`, com `ModelPatchLoader`,
      todos do núcleo do ComfyUI. O arquivo é o
      `anima-lllite-any-test-like-v2.safetensors` (16 MB, kohya-ss, pasta
      `model_patches`), já no `comfyforge.json` do pacote. Os pesos `lineart-1` e
      `scribble-1` do mesmo repositório são da geração Preview3 e não foram usados: o
      `any-test-like-v2` é o treinado para o Anima-Base v1.0 e aceita linhas, rabisco
      e tons de cinza. Mesma licença não comercial do Anima.
    - **Medido em pod** (RTX A6000, 7 de dezembro, Anima-Turbo em 10 passos, chamando
      `render` direto): a saída do Canny serve ao peso, e o render com controle leva
      4,5 s contra 4,2 s sem. De 0,3 a 1,5: 0,3 guarda só a pose geral; 0,5 guarda pose
      e composição e deixa o prompt trocar o personagem (ficou o padrão); de 0,7 para
      cima o cabelo e as orelhas da imagem seguida vêm junto, mesmo contra o prompt.
      Com `size` de outra proporção, a imagem seguida é recortada pelo centro.
    - **Não testado:** pelo chat com o LLM local, e junto com LoRA num ComfyUI de
      verdade. Krea 2 não tem controle declarado (o único que existe pede custom node).

29. **Rabisco desenhado no chat (ControlNet, passo 2)** (versão 0.3.7).
    - Ferramenta `sketch(size?, package?)`: abre a mesma página MCP App do pincel, em
      modo folha em branco (caneta fina, borracha, Clear, Done), na proporção do
      tamanho pedido. Devolve um `sketch_id`.
    - A página manda os traços como texto para `save_sketch` (só a página a vê). O
      arthouse desenha a imagem (traço escuro em fundo branco, no tamanho do modelo) e a
      guarda como uma geração de `operation: sketch`, sem prompt.
    - O `render` segue o rabisco com o mesmo `control: {"generation_id": <sketch_id>}`
      do passo 28. Quando a imagem seguida é um rabisco, o nó que o pacote marca em
      `extract` (o Canny, no Anima) fica de fora, e o arthouse envia o desenho invertido
      (linhas brancas em preto, como o Canny produziria).
    - `edit` e `mark_area` recusam um rabisco. Os ids abertos por `sketch` ficam em
      memória: depois de reiniciar o arthouse, uma folha antiga não salva mais.
    - **Medido em pod** (RTX A6000, 8 de dezembro, Anima-Turbo): rabisco direto e
      rabisco passando pelo Canny dão resultado quase igual; ficou o direto. Um boneco
      de palitos é seguido de 0,5 para cima; um layout (montanha, casa, árvore) só cai
      no lugar em 1,0, então o rabisco tem padrão próprio (`drawing_strength: 1.0`).
      Uma forma solta vira o que couber: o círculo da árvore virou uma esfera. 4,3 s
      por render.
    - **Pelo chat** (Open WebUI 0.13.5, LLM local): pedido de folha, `sketch` com
      `size: tall`, desenho com o mouse, Done com a confirmação do Open WebUI, e
      `render` com o `control` certo. A imagem seguiu a pose. Nesse teste o LLM copiou
      a assinatura do link da imagem com um caractere a menos e o chat mostrou "Image
      unavailable" (o arquivo e o link devolvido pela ferramenta estavam certos).
    - **Não testado:** toque num celular de verdade.
    - Por causa do "Image unavailable": a assinatura do link de imagem passou de 32
      caracteres hexadecimais para 12 em três grupos (`?sig=k3fw-9xqp-m2ta`, ~59
      bits), mais fácil de o LLM copiar inteira. Links antigos continuam válidos.
      **Não rodado com o LLM**: a troca reduz a chance do erro, não a elimina.
    - Deixado de fora: desenhar por cima de uma imagem já gerada.

30. **Profundidade (ControlNet, passo 3); pose testada e deixada de fora** (versão 0.3.7).
    - Não foi preciso o `comfyui_controlnet_aux`: o núcleo do ComfyUI tem Depth
      Anything 3 (`LoadDA3Model`, `DA3Inference`, `DA3Render`) e SDPose
      (`SDPoseKeypointExtractor`, `SDPoseDrawKeypoints`), e a imagem 0.3.6 já os traz
      (ComfyUI de 2 de dezembro).
    - Anima ganhou o controle `depth`: `anima-lllite-depth-1.safetensors` (7,5 MB, da
      geração Preview3) sobre o mapa do `depth_anything_3_small.safetensors` (137 MB,
      pasta `geometry_estimation`). É a combinação do template oficial da Comfy. Os
      dois arquivos estão no `comfyforge.json`.
    - Um controle agora pode citar outros arquivos (`needs`), e `check_environment` e o
      erro de arquivo ausente cobrem todos. `drawing_strength` ausente quer dizer que
      o controle não segue rabisco: um rabisco só vai por `lines`.
    - **Medido em pod** (RTX A6000, 8 de dezembro, Anima-Turbo): o extrator pequeno deu
      o mesmo resultado que o de 1,3 GB. Pose simples (dançando) é seguida já em 0,5;
      uma pose incomum (agachada) se perde em 0,5 e é seguida em 0,7 (ficou o padrão);
      em 1,0 a silhueta do cabelo e da roupa vem junto. Com `lines` em 0,5 a mesma
      pose agachada também é seguida, mas o cenário (uma grade) vem junto. Render com
      profundidade: cerca de 9 s contra 4,3 s, com o LLM carregado na mesma GPU.
    - **Pose, testada e não incluída:** o SDPose extrai bem o esqueleto de uma pose em
      pé e erra as pernas na agachada; o peso `anima-lllite-pose-1` não levou a imagem
      à pose agachada nem em 1,5. Custaria 1,9 GB a mais. O próprio autor o descreve
      como o mais fraco. Voltar a olhar quando sair um peso de pose para o v1.0.
    - **Não testado:** `depth` pelo chat com o LLM local (se ele escolhe `kind` bem).

Página com diagramas e as imagens dos testes (privada, desatualizada em relação aos
passos 11 a 13): https://claude.ai/artifact/K7LGDaS83G1HQctoNqJVyS

31. **Profundidade no Krea 2** (versão 0.3.7).
    - `models/krea2/model.yaml` ganhou `controls.depth`: o control LoRA
      `depth-control-lora.safetensors` (862 MB, `Patil/Krea-2-depth-controlnet`, pasta
      `loras`, licença comunitária do Krea 2) sobre o mapa do Depth Anything 3 pequeno,
      o mesmo do Anima. O ComfyUI não carrega esse arquivo com nós próprios: os três
      nós `Krea2Control*` vêm do custom node `facok/comfyui-krea2-controlnet` (um
      arquivo Python, sem dependências), posto na lista `nodes` dos dois
      `comfyforge*.json` do pacote, fixado no commit `79ebfd3`.
    - No arthouse, um pedaço de controle pode usar `$vae` e `$latent`: o VAE e o latent
      vazio do workflow, achados pelos `anchors` do `generate` e conferidos na carga do
      pacote. `list_library` deixa de listar o arquivo de um controle entre os LoRAs.
    - **Medido em pod** (RTX A6000, 8 de dezembro, Turbo nvfp4, 8 passos, `render`
      direto): funciona, mas segue mais solto que o do Anima. Em 1,0 o layout de uma
      sala é seguido e uma pose agachada não; de 1,25 (o padrão) para cima a pose vem
      de forma aproximada; em 1,5 a imagem começa a perder nitidez; em 2,0 quebra (sai
      o próprio mapa). Ilustração chapada não pega a pose em nenhuma força. Mapa
      invertido piora: perto = branco está certo. Um render com controle levou cerca
      de 90 s contra 65 s sem, com o LLM na mesma GPU e os modelos recarregados a cada
      render.
    - **Não testado:** a variante fp8, junto com LoRA comum, pelo chat com o LLM, e o
      custom node instalado pelo `provision.sh` a partir do config (no pod de teste foi
      clonado à mão).

32. **Pose no Krea 2** (na tag `v0.3.8`).
    - `models/krea2/model.yaml` ganhou `controls.pose`: o LoRA
      `krea2_turbo_openpose_controlnet.safetensors` (228 MB, `thedeoxen/Krea-2-pose-controlnet`,
      Apache 2.0, pasta `loras`) sobre um esqueleto desenhado pelos nós SDPose do próprio
      ComfyUI (`sdpose_wholebody_fp16.safetensors`, 1,9 GB, pasta `checkpoints`). O
      esqueleto entra como imagem de referência do prompt, pelos dois nós do custom node
      `ostris/comfyui-krea2-ostris-edit` (um arquivo Python, sem dependências), posto na
      lista `nodes` dos dois `comfyforge*.json`, fixado no commit `7756566`. `kv_cache`
      tem de ficar ligado: desligado, a imagem sai destruída.
    - No arthouse, um controle pode ler `$prompt` e `$clip` (o texto e o codificador, achados
      pelo slot `positive`) e trocar outros fios além do do modelo (`also`): aqui, o
      positivo do sampler e a entrada do nó que zera o negativo.
    - **Medido em pod** (RTX 4090, 9 de dezembro, Turbo nvfp4, 8 passos; grafos diretos e
      depois `render` pelo arthouse): a pose agachada é seguida membro a membro, em foto e em
      ilustração chapada, igual de 0,6 a 1,3 (padrão 1,0); o `depth` só abaixa a figura.
      Pico de 10,4 GB de VRAM. Um salto em espacate foi desenhado errado pelo SDPose e se
      perdeu; duas pessoas viram um esqueleto só; em `large` a pessoa sai duplicada; com
      `size` de outra proporção o recorte pelo centro corta o esqueleto.
    - Testado e deixado de fora: `tori29umai/krea2-controlnet` (`krea2-anythng`, silhueta).
      Com uma foto como entrada devolve a própria foto recolorida. Pode servir para um
      rascunho colorido desenhado; isso não foi testado.
    - O custom node do ostris é o caminho para LoRAs de edição do Krea 2 (imagem de
      referência junto do prompt), se a edição por instrução vier a ser feita.
    - **Não testado:** a variante fp8, pelo chat com o LLM, e os custom nodes instalados
      pelo `provision.sh` a partir do config (no pod foram clonados à mão).

33. **Pose no Anima** (na tag `v0.3.8`).
    - Pesquisa (Hugging Face e GitHub; Civitai e Reddit não estavam alcançáveis): o
      `anima-lllite-pose-1` do kohya-ss é de Preview3 e o próprio autor o chama de
      "soft pose prior"; não há `pose-2`. Alternativas achadas e testadas em pod:
      o adaptador de referência do AnticPan (`AnticPan/Anima-Role-Ref-KV`, v3.1) e o
      control-LoRA de esqueleto do Claquasse (`Claquasse/Anima-Control-Pose`). Não
      testado: o 3D pose do toyxyz (pede um manequim 3D montado à mão).
    - `models/anima/model.yaml` ganhou `controls.pose`: um nó só,
      `AnimaRoleRefKVApply`, com a imagem seguida em `pose_image` e o arquivo
      `anima-role-ref-kv-v3.1.safetensors` (265 MB, pasta `loras`, licença não comercial
      do Anima). Sem esqueleto e sem o conversor Img2Pose do mesmo autor (um passo a
      mais, sem ganho no teste).
    - O nó vem da pasta `comfyui` do repositório do modelo no Hugging Face. O
      `comfyforge.json` do pacote o lista como `{url, ref, subdir}`; o `provision.sh` do
      `comfyui-docker` e o comfyforge passaram a aceitar `subdir` (só a pasta é
      baixada, sem os pesos do repositório, e vira `custom_nodes/<repo>`). **Uma imagem
      anterior a essa mudança clonaria o repositório inteiro e não carregaria o nó**:
      a tag do arthouse e o template só devem apontar para este config depois de a imagem
      nova estar publicada.
    - **Medido em pod** (RTX 4090, 9 de dezembro, Anima-Turbo v1.1, 10 passos; grafos
      diretos e depois `render` pelo arthouse): pose agachada e corrida de lado seguidas
      membro a membro, igual em 0,6, 1,0 e 1,5 (padrão 1,0); cerca de 20 s, como o
      `depth`. O `depth` é menos confiável para pose do que o passo 30 dizia: perdeu a
      corrida mesmo em 1,0 e, num dos testes, a pose agachada em 0,7. O adaptador não
      deixa rastro no modelo (render sem controle idêntico antes e depois). O do
      Claquasse seguiu de forma frouxa e desenhou os palitos em 1,5 e 2,0.
    - Cuidado nos testes: prompt de personagem de vestido com pose agachada gera
      enquadramento inadequado; os testes foram refeitos com adultos de roupa completa.
    - **Não testado:** pelo chat com o LLM, um desenho do `sketch` como guia de pose, e
      o nó instalado pelo `provision.sh` novo num pod (a função foi testada fora do pod,
      contra o repositório real).

34. **Editor de pintura e força do inpaint** (na tag `v0.3.9`).
    - `ui/mask.html`: um círculo do tamanho real do pincel acompanha o ponteiro (e
      aparece no meio ao mexer no tamanho); botão "Undo" e Ctrl+Z tiram um traço por
      vez; botão "Full window" pede `fullscreen` ao chat e só aparece quando o chat
      anuncia esse modo. O Open WebUI 0.13.5 anuncia só `inline` e o iframe dele não
      permite a tela cheia do navegador, então lá o botão fica oculto. Testado num
      navegador com um chat simulado; não testado no chat real.
    - Inpaint com força menor, medido em pod (RTX 4090, uma amostra por caso): um
      chapéu pintado sobre a cabeça de um coala refaz as orelhas com 1,0 e 0,9 e as
      mantém com 0,8, 0,7 e 0,6 (Krea 2 nvfp4); no Anima, mantém com 0,8 e 0,7. Um
      balão num fundo vazio (Krea 2) saiu com 1,0 e 0,7 e não saiu com 0,8. O padrão
      continua 1,0; a descrição de `edit` e a skill mandam passar 0,8 quando a coisa
      nova vai sobre algo que deve ficar.
    - Achado e não usado: `Cierpliwy/krea2-inpaint-edit` (LoRA de inpaint para os nós
      do ostris; recebe a área em preto, então também não vê o que havia nela) e
      `conradlocke/krea2-identity-edit` (General Edit V2, edição por instrução; pede
      o pacote de nós `comfyui-krea2edit` e tem licença não comercial).

35. **A página passa a ser o mcp-canvas** (tag `v0.3.9`, que o template do chat já usa).
    - `src/arthouse/ui/mask.html` saiu. O arthouse depende de `mcp-canvas`, instalado do
      GitHub num commit fixo (`pyproject.toml`, `uv.lock`); para atualizar a página,
      troca-se o commit e roda-se `uv lock`.
    - `mark_area` e `sketch` respondem com a configuração do mcp-canvas (chave
      `mcp-canvas` no texto e no `_meta`). A máscara ganha retângulo, elipse, laço,
      balde e inverter; continua uma máscara só por imagem (sem regiões).
    - `canvas.py` ficou com o que é do arthouse: onde a máscara é guardada, a borda suave
      e o arquivo que o ComfyUI lê.
    - Testado: a suíte, e `uv sync --frozen --no-dev` numa cópia limpa, como o pod
      instala. O teste num chat real está no passo 36.

36. **Open WebUI 0.14.0 e imagem do chat 0.3.8.**
    - `chat/Dockerfile` do `comfyui-docker` instala o Open WebUI 0.14.0; a imagem
      `tcpassos/comfyui-cloud-chat:0.3.8` é a 0.3.7 com essa troca, e o template do
      chat aponta para ela.
    - `provision-webui.py` não mudou: o caminho `/api/v1/configs/tool_servers`
      continua valendo na 0.14.0 (a tela passou a se chamar "Connectors").
    - Testado fora da imagem: um banco criado e provisionado na 0.13.5 sobe na 0.14.0
      com contas, ajustes e conversas (a migração não tem volta; a 0.13.5 não abre
      mais o volume).
    - Testado num pod novo com a 0.3.8 (RTX A6000), pelo chat com o LLM: gerar,
      `mark_area` abrindo a página do mcp-canvas, salvar a área com confirmação do
      Open WebUI e `edit` com `inpaint`. É o primeiro teste da página nova num chat
      real; o usuário também a viu abrir no Claude Desktop, com o arthouse local.
    - **Não testado:** `sketch` pelo chat, a busca no Civitai, um volume antigo
      migrando dentro do pod, e se o LLM passa força 0,8 no `edit`.

37. **Tema da página de pintura** (tag `v0.3.10`, que o template do chat já usa).
    - O mcp-canvas (`ef8e805`) ganhou tema claro: segue o tema que o chat informa, ou
      o do sistema quando o chat não diz nada; usa o fundo, a cor do texto e a fonte
      do chat quando ele os envia; acompanha a troca de tema com a página aberta.
    - No arthouse mudou só o commit fixado do mcp-canvas (`pyproject.toml`, `uv.lock`).
    - Testado: as suítes dos dois repositórios e o playground do mcp-canvas.
    - O teste em chat real está no passo 38.

38. **Tema e sketch testados no Open WebUI; cantos retos** (tag `v0.3.11`, que o
    template do chat já usa).
    - Pod novo (RTX A6000, imagem 0.3.8, `ARTHOUSE_REF=v0.3.10`), pelo chat com o LLM:
      - o Open WebUI 0.14.0 informa o tema à página e não envia cores; a página veio
        escura com o chat escuro num sistema claro, e clara no caso inverso;
      - `sketch`: a folha abriu, o desenho foi salvo e a imagem gerada o seguiu;
      - `mark_area` com o laço e `edit` com `inpaint` de novo.
    - Com o chat claro num sistema escuro, os cantos arredondados da página ficavam
      pretos: o navegador pinta o fundo do quadro quando o esquema de cores dele e o
      do chat diferem, e a página não tem como saber. O mcp-canvas (`2b3a9af`) passou
      a ter cantos retos, com um teste de navegador para isso.
    - O README do arthouse ganhou três prints desse pod (`docs/`).
    - **Não testado:** os cantos retos num chat real; o tema no Claude Desktop (não se
      sabe se ele envia cores).

39. **O que o uso local no Claude Desktop mostrou** (tag `v0.3.12`, que o template do
    chat já usa). O usuário testou o arthouse local com um ComfyUI portátil.
    - **Node ausente.** Faltava `AnimaLLLiteApply`, que é do próprio ComfyUI (o dele
      era antigo), e o assistente mandou instalar um node customizado: o arthouse só
      dizia o tipo, e a skill tratava todo tipo ausente como customizado. Agora o
      pacote pode declarar que tipos cada node customizado fornece (`custom_nodes` no
      `model.yaml`, opcional; declarado em `anima` e `krea2`), e o `check_environment`
      responde em `to_get_the_missing_nodes`: instalar aquele node, ou, para um tipo
      que ninguém declara, atualizar o ComfyUI. A skill `setup-environment` lê isso e
      tem os passos para o assistente instalar quando tem terminal. O arthouse continua
      sem instalar nodes. O ComfyUI-Manager (embutido no ComfyUI, ligado com
      `--enable-manager`) foi descartado: o node do `anima` fica numa subpasta de um
      repositório do Hugging Face.
    - **Painel.** A página tem uns 915 px no Claude Desktop e o painel direito tomava
      um terço. Até 1000 px ele vira uma faixa sob a imagem (mcp-canvas `ba615f8`).
    - **Desenho que sumia.** Ao voltar à conversa, o Claude recria a página e a folha
      vinha vazia. A página agora guarda os traços no armazenamento do navegador, sob
      os argumentos da ferramenta de salvar, e os repõe ao abrir (`30e65e5`). Se o
      chat não der armazenamento à página, nada é guardado e nada falha.
    - O Claude Desktop não pede confirmação quando a página chama `save_sketch`; o
      Open WebUI pede.
    - **Visto pelo usuário no Claude Desktop, com a `v0.3.12`:** o painel embaixo e a
      folha na largura toda; os cantos retos; o tema escuro (as barras um pouco mais
      claras que o fundo do chat: não se sabe se o Claude envia cores); o sketch
      salvo; e o desenho de volta ao trocar de conversa, ou seja, o Claude dá
      armazenamento à página. O Claude só passou a mostrar a página nova depois de
      fechado por completo.
    - **Não testado:** a resposta nova do `check_environment` contra um ComfyUI real
      e numa conversa; os passos de instalação da skill; os tipos declarados no
      `krea2`, tirados dos comentários do pacote; o desenho guardado e o painel no
      Open WebUI; o tema claro no Claude Desktop.

40. **Salvar sem apertar "Done"** (tag `v0.3.14`, que o template do chat já usa; a
    `v0.3.13` tem o salvamento automático ainda com o botão).
    - O usuário esquecia o "Done" e o assistente trabalhava sobre nada ou sobre um
      desenho anterior. A página agora chama a ferramenta de salvar sozinha quando o
      mouse sai dela e fica fora por 0,7 s: uma vez por mudança, nunca com a folha
      vazia, com um desenho que o navegador guardou, ou no meio de um traço. O "Done"
      continua e é o caminho no toque, onde nada avisa a página de que o usuário saiu.
    - Descartado, depois de uma revisão: salvar ao perder o foco (desenhar não dá foco
      à página, então clicar na caixa de mensagem não dispara nada); salvar a cada
      traço (uma confirmação por traço no Open WebUI); avisar o LLM pelo protocolo (o
      desenho teria de passar pelo modelo); ligar só no Claude (decisão do usuário:
      não engessar a página por um caso).
    - Visto pelo usuário no Claude Desktop (tag `v0.3.13`): o desenho é salvo ao levar
      o mouse para a caixa de mensagem.
    - Com isso o "Done" saiu da tela para quem usa mouse (mcp-canvas `f90ebe1`): só
      aparece em tela de toque, depois de um traço com dedo ou caneta, e depois de um
      salvamento que falhou.
    - O Claude tem ferramentas para o LLM chamar um widget aberto; a página poderia
      oferecer uma para o LLM mandar salvar o desenho na hora de gerar. Investigado e
      descartado (decisão do usuário: não fazer o que só funciona no Claude). Na
      especificação do MCP Apps as ferramentas da página (`appCapabilities.tools`, o
      chat chamando `tools/list` e `tools/call` na página) estão só no rascunho; o
      Open WebUI 0.14.0 não anuncia nem isso nem `ui/update-model-context`; e não há
      nada na especificação para a página guardar estado.
    - **Não testado:** o "Done" escondido em nenhum chat real; toque e caneta de
      verdade; o Open WebUI, onde a confirmação pode aparecer em hora inesperada (ao
      rolar o chat com o mouse sobre a página, depois de desenhar). Limpar a folha
      não chega ao arthouse: o que foi salvo antes continua valendo. (O Open WebUI e a
      folha limpa foram resolvidos no passo 41.)
41. **O desenho volta também onde a página não tem armazenamento** (tag `v0.3.15`,
    que o template do chat já usa; mcp-canvas `d08d719`, arthouse `313d353`).
    - Teste da `v0.3.14` no Open WebUI 0.14.0 (pod, LLM local): o "Done" fica
      escondido com mouse; desenhar e rolar sobre a página não pedem nada; levar o
      mouse à caixa de mensagem abre uma janela "Tool call" do Open WebUI, e
      confirmando o desenho é salvo e o `edit` com `inpaint` usa a área; sair de novo
      sem mudar nada não pede nada. O desenho guardado no navegador **não** funciona
      lá: a página não recebe armazenamento (`localStorage` dá `SecurityError`).
    - Medido no mesmo pod: o Open WebUI manda à página as mesmas mensagens ao abrir
      e ao recarregar a conversa (o resultado original da ferramenta), então a página
      não sabe que é uma volta; e deixa a página ler um recurso do servidor
      (`resources/read`) **sem** janela de confirmação, que só aparece em chamada de
      ferramenta.
    - Por isso: `save_mask` e `save_sketch` guardam o texto dos traços em
      `data/strokes/<id>.txt`; o recurso `arthouse://strokes/{sheet_id}` devolve esse
      texto (vazio quando não há); `mark_area` e `sketch` põem o endereço na
      configuração (`strokesResource`). A página usa primeiro o que o navegador
      guardou (é o mais novo, salvo ou não) e, sem isso, lê o recurso, quando o chat
      anuncia `serverResources`.
    - Desde a issue #120, a folha do `mark_area` tem id próprio (`sheet_id`), e não o da
      imagem: `masks/<id>.json` guarda a folha da máscara e se um `edit` já a usou.
      Máscara ainda não usada: `mark_area` reabre a mesma folha. Já usada: folha nova e
      vazia. `get_generation` diz ao agente onde a área está (`marked_area`).
    - Folha limpa depois de salva: a página chama a ferramenta de salvar com traços
      vazios, e o arthouse apaga a máscara, ou o desenho do `sketch` com a geração dele.
      Sem isso o desenho apagado voltaria ao reabrir.
    - **Testado no Open WebUI** (mesmo pod, arthouse `313d353`), com `mark_area`: abrir
      não pede nada; salvar pede uma confirmação; recarregar a conversa traz o
      desenho de volta sem pedir nada; limpar e sair pede uma confirmação e, ao
      recarregar, a folha continua vazia.
    - Folhas abertas por uma versão anterior continuam vazias ao recarregar: o
      resultado guardado na conversa não tem o endereço do recurso.
    - Visto pelo usuário no Claude Desktop (tag `v0.3.15`): funciona, com `mark_area`
      e com `sketch`.
    - **Não testado:** o `sketch` no Open WebUI com esta versão (só nos testes);
      toque e caneta; se o Claude Desktop deixa a página ler recursos (lá o navegador
      já guarda o desenho); limpar a folha no Claude Desktop.
42. **Edição por instrução, `instruct`** (tag `v0.3.16`;
    commits `508c176` e `0492ca2`). `edit` ganhou a operação `instruct` e o argumento
    `instruction`: muda o que a instrução diz e mantém o resto, sem área marcada. O
    pacote declara como (`operations.instruct` no `model.yaml`: arquivo, nós e onde
    ligam, como num controle); não há código por modelo.
    - A instrução fica num campo próprio do registro; o `prompt` continua sendo a
      descrição da imagem, para um `redraw` ou `upscale` posterior. Não aceita
      `strength`. Recusa imagem acima do `max_pixels` do pacote, apontando a imagem
      de onde um `upscale` veio. Os LoRAs da imagem de origem são herdados.
      `check_environment` informa nós e arquivo (`edits_unavailable`, `edit:instruct`).
    - **Krea 2:** LoRA `krea2_identity_edit_v1_2_r64` (conradlocke) com os nós de
      `lbouaraba/comfyui-krea2edit`. Com os nós do ostris o mesmo LoRA não preserva a
      imagem. Medido em Turbo fp8, Turbo nvfp4 e Raw, com LoRA herdado e empilhado.
      Fraquezas: trocar o fundo inteiro e remover coisas podem sair pela metade; no
      Raw, usar cfg 2 (em 3,5 exagera). Limite de 2,1 MP.
    - **Anima:** `AnimaEdit_v4_pre` (crimsonblade455, no Civitai, público) com o nó
      `AnimaRefAdapter` de `ElectronGirl/ComfyUI-Anima-Ref-Adapter`. A instrução entra
      como o prompt, em dois blocos: tags de abertura (qualidade, `safe`, contagem) e a
      ordem. Sem `safe`, uma remoção pôs uma personagem sugestiva na cena duas vezes
      em três; o arthouse não impõe a tag, o guia manda. Remoção e "deixar de noite" não
      funcionam bem: o guia manda usar `inpaint`. Limite de 1,1 MP.
    - Alternativas medidas e descartadas no Anima: AnimaEdit v3 (faz menos de cada
      coisa) e YAAE v0.2 com `ComfyUI-Cosmos-Reference` (quase nada muda no Turbo, e o
      download exige login no Civitai). O v3 no Hugging Face é fechado.
    - Testado pelo Open WebUI nos dois modelos: o LLM escolheu `instruct` sozinho e, no
      Anima, escreveu as tags com `safe`.
    - Um pod novo criado pelo template de chat em `v0.3.16` baixou o arquivo do Civitai
      sem `CIVITAI_TOKEN`, e o `instruct` rodou pelo Open WebUI (casaco azul para
      amarelo).
    - **Não testado:** `instruct` no Claude Desktop; tamanhos acima de ~1 MP no Anima.
      O nó do Anima tem o desenvolvimento pausado pelo autor e o v4 é "Preview".
43. **Controle `lines` no Krea 2** (tag `v0.3.17`; commit `884b57f`). O Krea 2 agora
    segue as linhas de uma imagem e um desenho do `sketch`, como o Anima; as operações
    e os controles dos dois pacotes ficaram iguais.
    - LoRA `krea2_lineart_edit_v1` (Cierpliwy, Krea 2 Community License), pelos nós
      do ostris que o `pose` já usa: nenhuma dependência nova. As linhas saem do
      `Canny` em 0,1/0,3; nos limiares do Anima (0,4/0,8) um rosto não deixa linha
      nenhuma. O detector "Realistic Lineart" que o autor recomenda é mais limpo, mas
      traria o `comfyui_controlnet_aux`. `depth` continua sendo o controle padrão.
    - **Desenho:** este LoRA pinta na imagem um traço grosso em vez de segui-lo. O
      controle declara `thin_drawing: true` e o arthouse reduz o traço ao esqueleto e o
      redesenha com 3 px, seja qual for o pincel (`control.thinned`, só Pillow). Força
      padrão 0,7; em 0,8 ainda sobra risco fino. O Anima não usa o campo.
    - Medido num pod (L40S, Turbo fp8), direto no ComfyUI e pelo arthouse, e pelo Open
      WebUI: o LLM escolheu `lines` sozinho para "siga as linhas daquela imagem", e um
      desenho feito na página `sketch` virou foto com cada coisa no lugar. A página
      `sketch` funcionou no Open WebUI nesta versão (salva quando o ponteiro sai da
      folha; o Open WebUI pede uma confirmação).
    - Fraquezas: folhagem sai pontilhada com o Canny; num desenho, um círculo (o sol)
      apareceu como um anel na foto; em 0,7 as formas ficam mais livres que o traço.
      No Krea 2 Raw a imagem sai granulada com o traço pintado (o pacote só declara
      variantes Turbo).
    - Descartados: `NK2E` canny (nó novo, o autor chama de experimental) e
      `tori29umai/krea2-controlnet` (segue só a silhueta; a versão de traço não saiu).
    - **Não testado:** junto com LoRA de estilo ou com outro controle; a variante
      nvfp4; tamanhos acima de 1280x1024; Claude Desktop.
44. **Krea 2 marcado como `tested`** (tag `v0.3.18`, que o template do chat já usa;
    commit `94d9ae9`). Muda o `status` no `model.yaml`, a tabela do README e o
    `models/index.json`. O template não foi conferido num pod novo nas tags
    `v0.3.17` e `v0.3.18`; o código da `v0.3.17` foi testado pelo chat num pod que
    apontava para o commit.
45. **Guia para adicionar um modelo** (`main`, commit `70ed43a`, depois da tag
    `v0.3.18`; só documentação). `docs/adding-a-model.md`, ligado pelo README: o que a
    pasta do pacote contém, o contrato que `controls` e `instruct` compartilham, o que
    cada capacidade promete ao chat e como conferir num ComfyUI real. O nome de um
    controle (`lines`, `depth`, `pose`) continua sendo convenção, não é verificado
    pelo código: o guia é onde a promessa de cada nome está escrita. Formalizar isso
    no código foi considerado e deixado de lado enquanto houver dois pacotes.
46. **Levantamento das lacunas de imagem** (`main`, commit `9a6d30a`; só
    documentação). `docs/capability-gaps.md`, ligado pelo README, feito por quatro
    agentes sem rodar nada: variações, expandir, referência de personagem e de estilo,
    imagem do usuário como origem, fundo transparente, refazer rostos, mais de um
    controle, prompt por região. A decisão sobre variações foi adiada (seção 6).
47. **`expand`** (tag `v0.4.0`).
    `edit(id, "expand", sides=[...])` aumenta a tela em 30% por lado pedido, na grade
    de 16 px, e pinta a área nova pelo caminho do `inpaint`; a imagem antiga volta
    intacta. Quem chama não passa `strength`; o pacote declara
    `expand: {max_pixels, strength}` (força padrão 1; Anima 0,8, medido). A máscara é própria (`edit_mod.expanded`): cheia em toda a
    área nova, sumindo em 64 px para dentro da imagem antiga; a `soft_mask` do
    `inpaint` deixaria o preenchimento vazar na emenda. A área nova é preenchida com a
    borda da imagem esticada, como o Fooocus. Uma revisão por agente trocou o limite
    de `max_side` por `max_pixels` e tirou o `strength` da proposta inicial. Medido
    num pod em 11/12/2026: os resultados estão na seção 6.
48. **Imagem de fora como origem, primeira parte** (tag `v0.4.0`).
    `import_image(url)` baixa uma imagem que está online e grava uma geração pronta
    com `operation: "import"`, sem prompt nem seed, no modelo ativo. O `edit` de uma
    importação exige `prompt`. O código está em `src/arthouse/imports.py`, em duas partes
    para que qualquer outra entrada termine no mesmo lugar:
    - `fetch`: só https na porta 443, sem usuário e senha no link; resolve o nome,
      recusa qualquer endereço que não seja público e conecta no endereço conferido;
      até 3 redirecionamentos, cada um conferido de novo; limite de 20 MB e de 30 s.
      Não usa proxy do ambiente, porque um proxy resolveria o nome outra vez. O motivo
      da guarda: o endereço vem do LLM, e o pod tem serviços locais sem senha
      (ComfyUI, llama-server, servidor do Civitai).
    - `prepared`: só PNG, JPEG e WebP, até 50 MP; primeiro quadro; orientação do EXIF
      aplicada; transparência sobre branco; mesmas proporções, área do tamanho padrão
      do pacote, lados em múltiplos de 16. Grava um PNG novo, sem os metadados do
      arquivo, e não guarda o original.
    **Segunda parte, a foto do próprio usuário:** `import_image()` sem `url` abre a
    página do mcp-canvas no modo novo `picture` (escolher arquivo, colar ou arrastar; a
    página reduz a imagem e salva sozinha). O envio tem dois caminhos e a página troca
    sozinha: com HTTP e `ARTHOUSE_PUBLIC_URL`, ela manda os bytes para
    `POST /images/<id>.png?key=<chave>`; se a conexão não puder ser feita (o quadro do
    chat proíbe, ou o arthouse está em stdio), chama a ferramenta `save_picture`. A chave
    é feita para aquela imagem, vale 15 minutos e fica em memória (`images.Uploads`);
    a rota responde ao preflight e libera qualquer origem, porque a página roda num
    quadro sem origem. Para o Open WebUI permitir a conexão, o arthouse declara o próprio
    endereço público em `_meta.ui.csp.connectDomains` do recurso da página
    (`_let_the_page_send`, chamado no `main`). O nginx da imagem de chat já encaminha
    `/images/` sem limite de corpo, então a imagem de chat não muda. O arthouse aponta
    para o mcp-canvas `7fb4c1f`. No mcp-canvas o
    modo ficou geral, sem nada do arthouse: envia PNG quando há transparência e JPEG
    quando não; o fundo branco e o tamanho final são decisões do arthouse
    (`imports.prepared`). Conferido com a página real num quadro sem origem contra o
    arthouse em HTTP, com a conexão permitida e proibida. **Privacidade:** cada `edit` copia a imagem de origem
    para a pasta de entrada do ComfyUI, e a porta 8188 segue sem senha (item 3 do
    trabalho técnico); com imagens do usuário isso pesa mais.
49. **Referência de personagem e de estilo** (`main`, depois da tag `v0.4.0`; ainda
    sem tag). Dois tipos novos de `control` nos dois pacotes, `character` e `style`,
    escolhidos pelas medidas de 11 e 12/12/2026:
    - Anima `character`: Role-Ref-KV v2.0 (arquivo novo, 264 MB) pelo nó que o `pose`
      já usa. É o único dos quatro com força (padrão 1; 1,5 traz também a roupa).
    - Anima `style`: SnapRef v2s FP8 (278 MB) no modo `style`, com o nó `SnapRef` da
      pasta `comfyui/snapref` do repositório do modelo (pede ComfyUI 0.29 ou mais).
    - Krea 2 `character`: o arquivo e os nós do `instruct` (Identity Edit v1.2), com a
      referência ao lado (`beside`) e `ref_boost` 2. Nenhum arquivo novo.
    - Krea 2 `style`: o LoRA de estilo do Ostris (457 MB), com `kv_cache` ligado.
    A única mudança no servidor: um controle cujo pedaço de workflow não usa
    `$strength` não aceita força (`control_mod.dialed`); o guia diz "It takes no
    `strength`" e quem passar uma é recusado. Não foi criado o campo `reference` que
    a revisão sugeriu: referência inteira ou recortada mediu igual, então ela é
    recortada para a forma do render como qualquer controle. Os guias dos dois
    modelos ganharam uma seção curta sobre como escrever o prompt, e a skill
    `generate-image` um item. Virou a tag `v0.5.0`. **Conferido pelo chat num pod
    com a tag (12/12/2026, L40S):** no Krea 2 o LLM local usou `character` para "a
    mesma mulher na praia", `style` para "no estilo daquela gravura" e `edit` com
    instrução para "deixe o suéter verde"; no Anima usou `character` com força 1,5
    quando pedido e `style` para a pixel art, e a força num `style` foi recusada com
    a mensagem certa, que ele explicou ao usuário. Um desvio: no Anima, "a mesma
    personagem num café" saiu por render comum, redescrevendo a personagem; a skill
    ganhou uma frase para usar `character` nesse caso (commit `ebcd2e7`, depois da
    tag, não conferida num pod). Visto também: o "Image unavailable" do Open WebUI
    aparece quando o LLM copia errado o nome do arquivo da imagem na resposta.
50. **Fundo transparente** (tag `v0.6.0`).
    `edit(id, "cutout")` devolve a mesma imagem em PNG com o fundo transparente. É a
    única operação que não parte do workflow `generate`: um grafo próprio com os nós
    de remoção de fundo do ComfyUI (`edit_mod.cutout_graph`), sem sampler, enviado
    por `gen_mod.start_graph`. O pacote declara só o arquivo
    (`cutout: {folder, file}`); os dois usam `birefnet.safetensors` (444 MB), porque
    os dois arquivos medidos deram o mesmo e esse é o menor. O registro guarda o
    prompt, a seed e o tamanho da origem, sem params. A prévia mostra o recorte
    sobre quadrados cinza (`_on_checks`), e não a imagem que fica por baixo do alfa.
    Um recorte é o último passo: `edit` e `mark_area` sobre ele são recusados,
    apontando a imagem de origem. Uma imagem importada pode ser recortada sem
    prompt. **Conferido num pod pelo chat** (12/12/2026, commit `1395b3a`): rodou nos
    dois modelos, o Open WebUI mostra a transparência, e pedir para ampliar um
    recorte fez o LLM ampliar a origem e recortar de novo.
51. **Dois controles num render** (tag `v0.6.0`).
    `control` aceita um objeto ou uma lista de dois, cada um com seu `kind`. O pacote
    declara em `control_pairs` os pares medidos; qualquer outro par é recusado antes
    de enviar qualquer coisa, dizendo quais existem. O Anima declara `lines` com
    `depth` e `depth` com `pose`; o Krea 2 nenhum (profundidade com pose saiu
    borrado). Os dois vão em ordem no fio do modelo (`_follow_all`), o primeiro
    decide o tamanho quando não vem `size`, e o registro guarda uma lista. Dois
    controles que trocam o mesmo fio além do do modelo são recusados ao carregar o
    pacote. Personagem com pose no Anima ficou de fora: funciona pelo mesmo nó com o
    arquivo v3.1, não empilhando dois controles. **Conferido num pod pelo chat**
    (12/12/2026, commit `1395b3a`): `lines` com `depth` e `depth` com `pose` rodaram
    no Anima; `lines` com `pose` e qualquer par no Krea 2 foram recusados com a
    mensagem certa e o LLM seguiu por um caminho que existe.
52. **`expand` sobre um sujeito cortado pela borda** (tag `v0.6.0`). Crescer
    para cima uma imagem em que a cabeça encosta na borda pintava uma segunda cabeça
    (ou orelhas). Medido em 12/12/2026 com quatro preenchimentos da área nova (borda
    esticada, cor única, borda borrada, ruído), duas forças e dois prompts. O que
    decide é o **prompt**: com o da própria imagem, que ainda pede o enquadramento
    fechado, o Krea 2 repetiu a cabeça em 12 de 12 na força do pacote, com qualquer
    preenchimento; com um prompt que tira o enquadramento fechado e diz que há
    espaço daquele lado, o Krea 2 saiu limpo em 9 de 9 e o Anima sem cabeça repetida
    em 16 de 17. O guia e a skill agora
    dizem isso. No código, a área nova passou a levar a borda **borrada**
    (`edit_mod.expanded`): sozinha, com o prompt antigo, levou o Anima de 2 limpas em
    6 para 3 em 5, e não muda nada nos lados, para baixo nem no Krea 2. Resto
    conhecido: no Anima a parede lisa nova às vezes ganha manchas ou rabiscos (2 de
    3 na conferência final), que um `inpaint` resolve; no Krea 2, crescer 30% para o
    lado de um retrato fechado às vezes pinta uma mão. O código final rodou contra o
    pod; a frase nova do guia **não** foi lida por um LLM no chat.
53. **O projeto passou a se chamar arthouse** (tag `v0.7.0`, 13/12/2026). O nome
    easel remetia só a imagem, e o projeto vai fazer vídeo. Mudaram o repositório
    (`tcpassos/arthouse`; o GitHub redireciona o endereço antigo), o pacote Python,
    o nome do servidor MCP e do plugin, as variáveis (`ARTHOUSE_*`), o rótulo das
    URLs assinadas, a imagem do chat (`tcpassos/comfyui-cloud-chat:0.7.0`), o
    comfyforge e o link no mcp-canvas. A versão do pacote e do plugin, que tinha
    ficado em 0.3.7, é 0.7.0. Ficaram com o nome antigo só o repositório aposentado
    `tcpassos/easel-stack` no Docker Hub e a tag `v0.2.0-easel.3` do fork do servidor
    do Civitai. A imagem do chat traz um volume antigo no boot: move
    `/workspace/easel` para `/workspace/arthouse`, apaga a instalação antiga do app,
    troca o modelo e o servidor de ferramentas `easel` no Open WebUI (o que a pessoa
    anexou ao modelo vem junto) e mantém a conta `admin@easel.local`. Conferido num
    pod: boot em volume novo, imagem pelo chat, e a migração com o estado antigo
    **montado à mão** sobre um volume novo (não veio de um pod que rodou a imagem
    antiga). O template `ga9y5isj3z` aponta para `0.7.0` e `v0.7.0` e **não** foi
    iniciado sozinho com esses valores. Não conferido: chats criados na versão
    antiga, que apontam para o modelo `easel`. Uma imagem de chat anterior à 0.7.0
    iniciada sem `EASEL_REF` instala a `main` e não sobe.
54. **Vídeo: desenho aprovado, nada implementado** (13/12/2026). Uma ferramenta
    nova, `run_workflow(workflow, inputs)`, roda workflows de vídeo declarados em
    `operations:` do `model.yaml`; `get_guide` lista e descreve, `get_generation`
    acompanha, uma entrada de mídia recebe um `generation_id`. O catálogo é curado
    por nós (o usuário não traz workflow); as ferramentas de imagem não mudam. O
    vídeo volta como arquivo na rota assinada, com uma folha de contato; o
    mcp-canvas não tem player. Wan 2.2 primeiro (`image_to_video`, `extend`), depois
    LoRAs e checkpoints da pessoa (par alto/baixo, receita ajustável gravada por
    `use_file`, sugestão lida da página do Civitai ou do Hugging Face pelo
    servidor), acabamento (`interpolate`, `upscale`, `extend_svi`), teste final dos
    tipos de checkpoint (sem destilação, arquivo único, GGUF) e LTX. Decidido
    também: SageAttention pela flag global na imagem do chat, depois de comparar os
    pacotes de imagem; volume do pod em 90 GB; campo da pasta de modelos na
    configuração do plugin. Foi avaliado e descartado adotar o `comfy-mcp` oficial
    (só stdio, 43 ferramentas, instala nós, vídeo volta como caminho de arquivo).
    Nenhum número de vídeo foi medido em pod.
55. **Vídeo: implementado e medido em quatro pods** (13/12/2026, versão 0.8.0).
    - **`run_workflow`** e os pacotes sem `generate`: contrato em `modelpkg.py`
      (`params` no topo do pacote, `output`, entradas `image`/`video` por
      `generation_id`, `like`, `max_seconds`, `fps`), execução em
      `render/workflow.py`, verificador por workflow (`missing`), vídeo na rota
      assinada com `Range`, folha de contato (`video.py`). 18 ferramentas na época.
    - **Pacote `wan22`** (`image_to_video`, `extend`), só nós do core. Receita
      medida: 4 passos, shift 5; mais passos ou shift 8 não deram ganho. 5 s a
      576x736 em 87 a 89 s numa A6000, com pico do ComfyUI perto de 17 GB. Cada
      `extend` deriva um pouco de cor; `ColorTransfer` não ajudou e ficou fora.
    - **LoRAs e checkpoints** (fatia 2a): `loras` em todo workflow do `wan22`,
      par alto/baixo achado pelo nome (`render/library.py`); `use_file` com
      `params` grava o perfil do checkpoint em `profiles.json` (`profiles.py`),
      com sugestão pelo nome do arquivo; `extend` herda LoRAs e receita do clipe
      de origem; `list_library` esconde LoRAs de velocidade e metades baixas;
      `max_mb` por tipo no pacote. Testado com a LoRA "Anime Style" v2 e um par
      DaSiWa TrueVision (que **não** é fundido: precisa da LoRA de velocidade).
      Nenhum checkpoint com destilação fundida rodou.
    - **Instalador**: o Civitai responde 429 depois de cerca de cem pedidos no
      mesmo link; um download agora usa no máximo 64 pedidos e repete o pedaço
      recusado.
    - **Pacote `video`** (`trim`, `join`, `interpolate`, `upscale`), só nós do
      core: RIFE v4.26 e SeedVR2 3B fp8. Medido: cortar e juntar cerca de 10 s,
      interpolar 34 s para 5 s de vídeo, ampliar para 1152x1472 cerca de 150 s
      para 5 s, pico perto de 11 GB. O LLM local encadeou cortar, interpolar e
      ampliar sozinho a partir de um pedido em linguagem comum.
    - **Imagem do chat** `0.8.0-rc1`: SageAttention instalado e ligado por
      `chat/sage-flag.sh`, inserido no entrypoint herdado pelo `chat/Dockerfile`;
      `ARTHOUSE_RENDER_WAIT` 170; nginx sem buffer em `/images/`; a skill
      `generate-video` entra no prompt do sistema.
    - **Não feito**: leitura da página do arquivo (fatia 2b: receita sugerida,
      palavras de ativação, esconder LoRAs de outro modelo); conferência de
      família no modelo de vídeo, checkpoints sem destilação, de arquivo único e
      GGUF (2c); `extend_svi` e NAG; vídeo trazido de fora; LTX e áudio. Não
      medido: Sage ligado contra desligado, upscale acima de 5 s ou em placa
      menor que 48 GB, a variante `int8_convrot` do SeedVR2, o caminho "running"
      seguido de `get_generation` pelo chat (todo clipe terminou antes dos 170 s).
56. **Instalação pelo chat: pacotes e custom nodes** (13/12/2026, versão 0.9.0).
    - **`install_package`** instala o que falta da lista do próprio pacote
      (`comfyforge.json`): modelos pelo baixador do `install_file`, sem o limite
      por tipo, e custom nodes. **`install_node`** clona qualquer repositório
      https em `custom_nodes` (a pasta ao lado de `models`), com `ref` e `subdir`,
      e instala o `requirements.txt` no Python que roda o ComfyUI (`nodes.py`;
      no Linux ele é lido do processo, em `/proc`). As duas descrevem primeiro e
      só rodam com `confirm`. 20 ferramentas.
    - **Segundo plano** (`jobs.py`): a chamada responde na hora e o
      `check_environment` mostra o trabalho em `installing`. Só em memória:
      chamar de novo continua do que falta.
    - **Reinício do ComfyUI**: só depois de duas checagens com a fila vazia.
      Usa o comando de `ARTHOUSE_COMFYUI_RESTART` (a imagem do chat define
      `comfy-restart`, e o `comfy-entrypoint` inicia o ComfyUI de novo); sem
      ele, o ComfyUI-Manager se existir; sem nenhum, avisa a pessoa.
    - **Por que não o ComfyUI-Manager para instalar**: no pod o nginx republica
      o ComfyUI sem senha, e o Manager aceitaria instalação por endereço de
      qualquer pessoa com o link; ele também não instala subpasta de repositório
      (dois nodes do Anima são assim).
    - **Medido num pod** (A6000, imagem `0.9.0-rc1`): pod criado pela
      configuração do comfyforge com anima + wan22 + video subiu com os seis
      workflows prontos; `wan22` apagado e reinstalado pelo chat, 36 GB em cerca
      de 6 min, com o LLM pedindo confirmação antes; `install_node` com
      dependências (VideoHelperSuite, rgthree) carregou após reinício de uns
      15 s sem o contêiner cair; com um vídeo em andamento o reinício esperou.
      Upscale de 8 s em cerca de 4 min, coletado pelo caminho "running".
    - **Não testado**: node cujas dependências falham ou impedem o ComfyUI de
      subir (o contêiner encerraria); uso fora do pod; achar o Python do
      ComfyUI fora do Linux.

57. **Página do arquivo, outros formatos de checkpoint, SVI, NAG e LTX 2.5**
    (14/12/2026, versão 0.10.0).
    - **Medido num pod** (A40, imagem 0.10.0, `ARTHOUSE_REF=v0.10.0`, config com anima,
      wan22 e video), pelo arthouse rodando fora do pod contra o ComfyUI dele:
      `render` do Anima em 25 s; `image_to_video` de 5 s em 129 s; `extend_svi` três
      vezes seguidas (128, 131 e 136 s), 5 s para 19,3 s, 76 quadros novos por vez. Num
      vídeo, as emendas não mostraram fantasma da âncora nem salto: a diferença entre
      quadros nelas fica dentro da variação do vídeo (média 9,0; emendas 6,7 a 11,9), e
      a pessoa, a roupa e as cores se mantêm. `nag` 11 com negativo rodou em 116 s, sem
      erro; a diferença para o mesmo seed sem NAG é pequena.
    - **Pelo chat, noutro pod** (13/12, imagem 0.10.0, arthouse no commit cf46210, o
      mesmo conteúdo da tag): o LLM fez a imagem do Anima (347 s a frio, carregando o
      modelo do disco) e chamou o `image_to_video` sozinho; o resultado do vídeo não foi
      visto, a conexão caiu.
    - **Medidos depois, no item 58**: página do Civitai ao vivo, GGUF, checkpoint não
      destilado e all-in-one, e o `ltx25`.
    - **Página de espera**: o nginx só sobe no fim do entrypoint da base, depois do
      provisionamento. No pod de 13/12, com o config de vídeo, a porta mostrou o 502 do
      Runpod por uns 15 min e abriu direto no login. A página em si ainda não foi vista
      num pod; deve aparecer só quando o provisionamento termina antes do LLM, como no
      config só do Anima.
    - **Página de espera, conferida** (14/12): num pod criado pelo template sem nada
      trocado, ela apareceu em cerca de 1,5 min, mostrou o download do LLM, a
      conferência do arquivo e o carregamento na GPU, e abriu o login sozinha em cerca
      de 4,5 min.
    - **Página do arquivo** (`pages.py`): lê a versão no Civitai e o card no Hugging
      Face, guarda em `pages.json`. `install_file` recusa um arquivo cuja página diz
      outro modelo base; `list_library` esconde LoRAs de outro modelo (pela página ou
      pelas camadas, em `weights.py`); `use_file` sugere a receita da página (passos,
      cfg, shift, sampler, scheduler, LoRA de velocidade) e, nos pacotes de imagem, só
      guarda o que vier em `params`; `render` e `run_workflow` avisam das palavras de
      ativação que faltam no prompt. O texto do autor é limpo (sem endereços, ASCII,
      curto) e marcado como dado.
    - **wan22 em outros formatos**: GGUF (troca o nó pelo `UnetLoaderGGUF` do
      ComfyUI-GGUF pela extensão), checkpoint não destilado (`cfg`, `speed_lora` 0,
      teto de 12 passos com o LoRA de velocidade ligado) e arquivo único "all-in-one"
      (`checkpoint`, grafos `*_single.json`: um modelo, sem LoRA de velocidade, só os
      LoRAs low-noise).
    - **`wan22.extend_svi`** (KJNodes `WanImageToVideoSVIPro` com o par SVI 2.0 Pro):
      âncora no primeiro quadro do vídeo, movimento nos últimos 5, clipe de 81
      quadros juntado por cima dos 5 últimos. **`nag`** (`WanVideoNAG`) faz o negativo
      valer em cfg 1; em 0 os nós saem do grafo (campo genérico `bypass`), e o pacote
      não precisa do KJNodes. O `comfyforge.json` do wan22 passa a instalar o KJNodes e
      os dois LoRAs do SVI (40,5 GB no total).
    - **Pacote `ltx25`** (experimental): vídeo com som a partir de uma imagem, do
      template da Comfy-Org convertido para API, sem o melhorador de prompt, com as
      proporções da imagem a 0,9 MP. LoRA nas duas passadas (`shared` no insert). O
      repositório da Lightricks é fechado: o `HF_TOKEN` precisa ser de uma conta que
      aceitou os termos. `video.interpolate` agora leva o áudio junto.
    - Revisado por dois agentes Fable (arquitetura e código) antes do commit; o que
      eles apontaram foi corrigido, menos o que depende de render (abaixo).

58. **Resto do item 57, medido** (14/12/2026, imagem 0.10.0, A40, volume de 200 GB,
    arthouse v0.10.0 rodando fora do pod contra o ComfyUI dele). Os tempos incluem o
    carregamento do modelo quando ele é o primeiro do tipo.
    - **Páginas ao vivo**: 9 versões do Civitai e 3 cartões do Hugging Face. O modelo
      base saiu certo em todas (um LoRA do Krea 2 e um do wan22 recusados para o pacote
      errado), e as receitas vieram certas: passos e cfg do Anima Turbo, "sem LoRA de
      velocidade" e uni_pc/simple de um checkpoint DaSiWa, euler_a/beta do all-in-one
      do Phr00t. Na página do GGUF "Rapid" só o scheduler foi lido.
    - **GGUF Q4_K_M** (QuantStack, par high/low): `use_file` achou o par e trocou o
      carregador; `image_to_video` 217 s, `extend` 128 s. O cabelo clareia um pouco ao
      longo do clipe.
    - **All-in-one** (Phr00t v10, 23,4 GB): `image_to_video` 109 s, `extend` 110 s,
      sem problema visível. Instalado pelo config, o arquivo não tem página guardada,
      então rodou com a receita do pacote (euler/simple), não a da página.
    - **Não destilado** (o próprio fp8 do pacote com 20 passos, cfg 3,5, `speed_lora`
      0 e negativo): `extend` 683 s, sobre o vídeo do GGUF, com resultado bom. O
      `image_to_video` ocupou a GPU por cerca de 11 min, mas o resultado não foi
      coletado (ver o achado abaixo). Cerca de 5 vezes mais lento que o destilado.
    - **`ltx25`** (21,5 GB de modelo int8): 5 s a 832x1088 e 24 fps em 193 s, com o
      carregamento; áudio AAC estéreo, e o espectrograma mostra fala no meio do clipe e
      som de ambiente. O uso de VRAM do pod chegou a 41,2 GB com o LLM (19,7 GB sem
      gerar nada). Os 5 arquivos baixaram com o `HF_TOKEN` da conta que aceitou os
      termos.
    - **Achado**: ao carregar um modelo, o ComfyUI fica sem responder por alguns
      segundos (6,7 e 7,3 s medidos num wan22 comum). Duas vezes, depois de trocar de
      modelo, uma consulta passou dos 10 s do limite (a duração não foi medida), e o
      `run_workflow` devolveu "ComfyUI não respondeu" com o vídeo rodando. O chat
      poderia pedir de novo e pagar o vídeo duas vezes. **Corrigido, só com testes
      unitários**: a espera repete as consultas sem resposta, cada uma com até 20 s,
      até uns 90 s depois da primeira que falhou; um 5xx do proxy conta como sem
      resposta; e, se o ComfyUI parar de responder depois de aceitar o trabalho,
      `render`, `run_workflow`, `get_generation` e as edições devolvem o
      `generation_id` como "running", com uma nota para coletar com `get_generation`
      e não pedir de novo. Fica em aberto: um timeout no próprio envio
      (`/prompt`) ainda pode deixar um trabalho na fila sem `generation_id`.

59. **Versão 0.11.0** (14/12/2026). Junta o que entrou na main depois da 0.10.0:
    - A espera do ComfyUI que trava ao carregar um modelo (fim do item 58).
    - **Token na 8188**: a skill `setup-environment` cria pods com
      `COMFYUI_TOKEN={{ RUNPOD_SECRET_comfyui_token }}`; o arthouse fala com a 8189
      dentro do pod e envia `ARTHOUSE_COMFYUI_AUTH` quando roda fora dele.
    - **Modelo próprio pelo config** (`"role": "arthouse:<pacote>.<param>"`), aplicado
      com `use_file`; `models/index.json` ganha `main`, `identity` e `base_models` para o
      seletor do comfyforge; o pacote `video` vira "Video tools".
    - **Download parcial**: um arquivo de `role` que o ComfyUI lista ainda baixando, ou
      cortado (arquivo de controle `.aria2`, safetensors ou GGUF menor que o cabeçalho
      diz), espera; uma recusa fica em `roles-refused.json` com tamanho e data e é
      tentada de novo quando o arquivo muda. O `provision.sh` do comfyui-docker baixa
      para `.<nome>.part` e renomeia ao terminar, e retoma o que falhou no boot seguinte.
    - **Página do GGUF "Rapid"**: o "scheduler: simple" era falso (um "/" de link). Uma
      página que diz ser conversão de um repositório do Hugging Face traz o cartão dele,
      usado quando a página não tem receita; as linhas da versão do arquivo ("**V9:**")
      são lidas primeiro. Para o Rapid v9 sai 4 passos, cfg 1, euler_a/beta.
    - Revisado por agentes Fable (plano e código), 418 testes.

60. **Setup saiu do arthouse** (14/12/2026, decisão do Tiago). Criar, ligar e desligar
    pod, montar e publicar o config e as regras de preço e token foram para o plugin
    público [comfyforge-plugin](https://github.com/tcpassos/comfyforge-plugin) (skill
    `deploy-comfyui`, lê `models/index.json` numa tag fixa em `catalog.mjs`). A skill
    `setup-environment` do arthouse ficou só com conectar a um ComfyUI que já existe
    (endereço ou local), instalar o que falta no mesmo disco e o render de teste.

61. **Versão 0.11.1** (14/12/2026). Só skills e docs: a criação de pod saiu para o
    plugin `comfyforge-plugin` (item 60), `setup-environment` ficou com conectar a um
    ComfyUI que já existe, `local.md` usa `install_package` e `comfyforge@1`, e a
    generate-image não manda mais a uma skill que cria máquina. Código e catálogo
    iguais aos da 0.11.0 (por isso a `ARTHOUSE_REF` do site e a `DEFAULT_REF` do plugin
    podem ficar em `v0.11.0`). 417 testes.

62. **Versão 0.11.2** (14/12/2026). O agente do chat, sem o pacote `video`, baixou o
    RIFE com `install_file` numa pasta errada e entrou em loop: a recusa do
    `run_workflow` entregava o link cru. Agora recusas, guia e `check_environment`
    mandam a `install_package(package=...)`; com a instalação em andamento o
    `run_workflow` manda parar; o `install_file` recusa arquivo de pacote que iria para
    outra pasta; as skills do chat proíbem baixar modelo ou node solto. No comfyforge,
    marcar Wan ou LTX no editor avançado marca `video` junto. A Anima passa a baixar o
    VAE do mesmo link do Krea 2. `ARTHOUSE_REF` do site e `DEFAULT_REF` do plugin vão
    para `v0.11.2`. 425 testes.
63. **Versão 0.12.0** (14/12/2026). `play_video` mostra o vídeo pronto num player dentro
    do chat (pacote `mcp-media`, fixado por commit; precisa de cliente com MCP Apps e do
    arthouse por HTTP com endereço público). O `wan22` ganha `loop` (começa e termina na
    mesma imagem) e `first_last` (de uma imagem a outra), os dois com forma de arquivo
    único, e `resolution` 480 (padrão) ou 720 em `image_to_video`, `loop` e
    `first_last`. O `video.upscale` emenda os pedaços do SeedVR2 com transição e o
    `video.interpolate` aceita FILM (arquivo opcional do pacote) além do RIFE; os guias
    mandam ampliar antes de interpolar. `render`, `edit`, `run_workflow` e
    `get_generation` mandam o progresso do ComfyUI (pelo `/ws`) ao cliente MCP; a imagem
    do chat 0.12.0 mostra como linha de status. Dependências novas: `mcp-media` e
    `websockets`. PRs #11 a #16. `ARTHOUSE_REF` do site e `DEFAULT_REF` do plugin vão
    para `v0.12.0`; imagem do chat 0.12.0 e template `ga9y5isj3z` atualizados. 451
    testes.

64. **Fase LTX, parte de código** (15/12/2026, ainda sem pod). O `ltx25` ganha
    `text_to_video` (template da Comfy-Org, proporção pelo `ResolutionSelector`),
    `first_last` e `loop` (duas passadas com `LTXVAddGuide` no quadro 0 e no -1, força
    0,7 e 1,0, como o workflow do UCHIJ; o loop tira o último quadro e corta o som junto,
    sem crossfade) e `extend` (os últimos 17 quadros guiam o começo do clipe novo, como no
    guia da Lightricks; o som novo entra depois de 17/24 s, sobre o som do vídeo posto
    em cima de silêncio do mesmo tamanho, para vídeo mudo não deslocar o som; vídeo de
    até 30 s e 1664 px). Troca de checkpoint: GGUF pelo
    nó do city96 e `speed_lora` (padrão 0, fora do grafo) com a LoRA destilada para um
    arquivo "dev"; o nome do arquivo ("dev", "undistilled") e a página ("bring your own
    LoRA", "not distilled") ligam a LoRA só onde ela é desligada por padrão (o wan22
    segue igual), e o nome agora completa o que a página não diz.
    A LoRA (8,9 GB) não entra no `comfyforge.json`: o guia manda perguntar e usar
    `install_file`. `megapixels` ancora no nó "picture size". Proposta e plano do pod:
    `proposta-ltx-fase.md` na pasta do projeto. Nada disso rodou num ComfyUI.

65. **Fase LTX, medida no pod** (15/12/2026, A40 48 GB, arthouse 675a1c5). Os cinco
    workflows rodaram e foram conferidos (quadros e som): i2v 5 s em 141-186 s, 10 s em
    203 s, t2v 152 s, first_last 162 s, loop 157 s (fecha, sem estalo no som), extend
    +5 s 182 s; pico de 21-24 GB no ComfyUI. Checkpoints: int8 destilado do Civitai
    169 s, GGUF Q8 do unsloth 236 s (23,4 GB), dev oficial com `speed_lora` 1 (o
    `use_file` ligou pelo nome) 208 s; dev sem a LoRA sai borrado. Fraqueza: no extend
    o som novo não segue o velho (veio bem mais alto, com ~20 ms de pausa na emenda),
    escrita no guia. `ltx25` passa a `tested`, volume 80 GB. `import_image` num pod só
    com vídeo pedia `package`; agora guarda a imagem para o vídeo, como sem pacote de
    imagem. Vídeos e tabela: `video/testes-ltx/` na pasta do projeto.
66. **Versão 0.13.0** (15/12/2026). Fase LTX (itens 64 e 65): o `ltx25` sai de
    experimental para `tested`, com `text_to_video`, `first_last`, `loop` e `extend`
    além do `image_to_video`, troca de checkpoint (GGUF, dev com `speed_lora`) e volume
    de 80 GB; `min_vram_gb` 28 (pico medido 24 GB), para o site indicar placa de 48 GB
    com o LLM do chat. A skill `generate-video` usa `text_to_video` quando não há imagem
    pedida ou modelo de imagem. `import_image` funciona num ComfyUI só com vídeo. `ARTHOUSE_REF` do site,
    `DEFAULT_REF` do plugin e o template do chat vão para `v0.13.0`; a imagem do chat
    continua a 0.12.0 (nada nela mudou). 474 testes.
67. **Versão 0.14.0** (15/12/2026). Junta o que entrou desde a 0.13.0:
    `compare_images` (#20) e `show_images` com envio por bytes sem URL (#23);
    `import_image(attachment=..., path=...)` pega a imagem anexada no chat ou um arquivo
    local, e a página da imagem passa a ser `ask_for_image` (#21; `import_image()` sem
    argumento agora dá erro); instalação sem git, com mcp-canvas e mcp-media por tarball e
    `uv run --frozen` (#22); ritmo natural no Wan (`motion`, formulário antes do primeiro
    clipe, #24); a linha do tempo de vídeo (`plan_scene`, `get_scene`, `scene_update`,
    `render_scene`, só `wan22`, #25 e #30); `edit(area=...)` acha a parte pelo SAM 3.1 e
    pelos YOLO (#26), com o complemento `areas` (todos os detectores) e o SAM 3.1, o YOLO
    de rosto e o Impact Pack/Subpack nos configs do Anima e do Krea 2, que o pod instala
    no boot (#29; o detector NSFW só vem pelo `areas`); `first_last(end="similar")` no Wan e no LTX
    (#27); série de cenas consistentes e `make_board` (#28); README novo. Imagem do chat
    `comfyui-cloud-chat:0.14.0` (comfyui-docker #13 a #15: anexo por sessão, páginas sem o
    diálogo "Tool call", regras do chat seguem o `next`), sobre a mesma base de 14/12.
    `ARTHOUSE_REF` do site, `DEFAULT_REF` do plugin e o template vão para `v0.14.0`.
    618 testes. Plano: `release/plano-lancamento-0.14.0.md` nos arquivos do projeto.
68. **arthouse no Cursor** (15/12/2026). Lido no Cursor 3.34.23: o plugin lê o
    `.mcp.json` antes do `mcp.json` (o primeiro que define um servidor ganha), troca só
    `${CLAUDE_PLUGIN_ROOT}`/`${CURSOR_PLUGIN_ROOT}` e deixa literal o que não conhece; por isso
    as imagens iam para uma pasta chamada `${CLAUDE_PLUGIN_DATA}` dentro da instalação do
    Cursor. Agora um `${...}` não trocado é ignorado e, sem pasta, os dados vão para
    `<repo>/data` (se já existe) ou para a pasta do usuário (`%LOCALAPPDATA%\arthouse`);
    `check_environment` aponta a pasta antiga. (A lista de clientes por nome que havia
    aqui para o Cursor saiu no item 74.) Sem
    `ARTHOUSE_COMFYUI_MODELS_DIR`, com o ComfyUI num endereço local, o arthouse pergunta as
    pastas ao ComfyUI (`/internal/folder_paths`) e só as usa se os arquivos listados estão
    neste disco; antes, a recusa ("instale na máquina do ComfyUI") levava o agente a baixar
    modelos à mão. Recusas dizem para não contornar. Tokens do Civitai/HF chegam ao servidor
    `arthouse` pelo plugin.

69. **Versão 0.15.0** (16/12/2026). Junta o que entrou desde a 0.14.0: a cena leva
    ritmo, LoRAs, semente e fim parecido, cai no `extend` sem os arquivos do SVI e junta os
    blocos sozinha quando terminam (#32); arthouse no Cursor (#33, item 68); regra do
    rascunho: o tamanho do pacote e até `ARTHOUSE_DRAFT_SECONDS` (10) s de vídeo por
    mensagem rodam direto, o resto (720, mais segundos, versão final) espera o sim por
    formulário, por `needs_yes` ou pelo botão Generate do editor; `plan_scene` na forma
    curta (`seconds`, `start`, `end`, `beats`); clipe ou cena nova do `wan22` sem `motion` sai no
    ritmo natural (cerca de 3 vezes mais lento; `motion: fast` volta ao antigo); o editor só se diz mostrado com página e
    URL pública; `list_generations` com `part_of`/`recent_scenes`; continuar uma peça de
    cena não vira `extend` solto sem o sim (#34); instruct do Anima em cfg 1 com o negativo
    da imagem (#35); `render(count=2..4)` com uma semente por versão (#36);
    `compare_images` não pergunta qual manter depois de upscale ou edição (#37). Imagem do
    chat `comfyui-cloud-chat:0.15.0` (comfyui-docker #17: regras para página na tela e
    `needs_yes`), sobre a mesma base de 14/12. `ARTHOUSE_REF` do site, `DEFAULT_REF` do
    plugin e o template vão para `v0.15.0`. 712 testes. Teste no pod com a 0.15.0-rc1:
    `video/teste-fase12/resultado.md`; plano: `release/plano-lancamento-0.15.0.md`, nos
    arquivos do projeto.

70. **Metadados do Civitai também no ComfyUI local** (16/12/2026). No PC do Tiago, a
    imagem da pasta `output` do ComfyUI chegava ao Civitai só com o prompt: o arthouse só
    reescrevia esse arquivo com `ARTHOUSE_COMFYUI_OUTPUT_DIR`, e o hash dos arquivos nunca
    rodava (até a 0.13 exigia `ARTHOUSE_COMFYUI_MODELS_DIR`). Agora: sem a variável, a pasta
    `output` vem do `--output-directory`/`--base-directory` que o `/system_stats` informa ou
    fica ao lado da `models` descoberta; um arquivo lá só é trocado se for a mesma imagem
    que o arthouse baixou, tirando o texto `parameters` (`pnginfo.same_image`). O texto vai
    sempre que o sampler é conhecido, com `Model:`; `Civitai resources` só com versão
    conhecida. Quando a consulta por hash termina depois do render, as imagens daquela
    geração (cópia do arthouse e arquivo do ComfyUI) recebem o texto de novo
    (`server._retag_waiting`), só enquanto o arthouse roda. A consulta procura o arquivo em
    todas as pastas que o ComfyUI lê para aquele tipo (`unet`, `extra_model_paths`), e um
    "o Civitai não conhece" vale uma semana. O pacote anima nomeia no Civitai o Base 1.0 e
    os Turbo 1.1, 1.2 e 1.2b. Sem leitura do `.metadata.json` do LoRA Manager (decisão do
    Tiago: nada de depender de um nó opcional). Upload de teste no Civitai confirmou o
    vínculo do checkpoint pelo `Civitai resources`.

71. **Versão 0.16.0** (17/12/2026). Junta o que entrou desde a 0.15.0: elementos
    (personagens, lugares, objetos e estilos guardados entre cenas, ferramenta `elements`,
    quadros da cena feitos deles por `scene_keyframe`, `plan_scene(elements, start_plan,
    aspect)`; #39, nasceu `cast` e virou `elements` antes da tag); a página de Elementos
    (`elements_studio`: criar e editar à mão, retratos, provas numa cena, modelo e LoRAs
    por elemento; #44, #45); elementos no editor da cena, quadro de cada bloco pelo texto e
    por quem aparece, `show_scene`, ritmo e qualidade da cena no rodapé, aviso ao chat
    quando o vídeo fica pronto, `improve_video` com opções numeradas, cena com o arquivo do
    `use_file` e `render_scene` conferindo arquivos antes de enfileirar (#43); sem modelo de
    imagem, as páginas não oferecem desenhar (#46); textos das páginas em
    `locales/<idioma>.json` (#47); vídeo de anime ampliado pelo 2x-AnimeSharpV4 em vez do
    SeedVR2 (#48); Anima Turbo 1.2b como padrão (#41; instalação só com o 1.1 precisa
    baixar o 1.2b); LoRA do Anima no Anima 2.9B com blocos renumerados (#42); metadados do
    Civitai no ComfyUI local (#40, item 70). Imagem do chat `comfyui-cloud-chat:0.16.0`
    (comfyui-docker #19: páginas do arthouse mandam mensagem ao chat sem o diálogo), sobre a
    mesma base de 14/12. `ARTHOUSE_REF` do site, `DEFAULT_REF` do plugin e o template vão
    para `v0.16.0`. 850 testes. Volta para a 0.15.0 não abre cenas gravadas pela 0.16.0.
    Plano e teste: `release/plano-lancamento-0.16.0.md`, nos arquivos do projeto.

72. **Versão 0.17.0** (17/12/2026). Junta o que entrou desde a 0.16.0: o pacote `angles`
    (outro ângulo de um lugar a partir da foto principal, Qwen Image Edit 2511 com as LoRAs
    Lightning e Multiple Angles fixadas por commit e sha256; "+ Vista" na página de
    Elementos; `run_workflow` devolve imagem; #60, com o guia listando pacotes só de imagem
    em "Image tools" e não em "Video"); lugar mantido pela foto nos quadros da cena, no
    Anima pelo controle de linhas (#52) e no Krea 2 pelo controle `character_in_place`, com
    segunda imagem `$second_image` (#53); página de Elementos redesenhada e nomes
    repetidos recusados (#52); arquivo de modelo por personagem (`Entry.models`, campo
    Checkpoint, um arquivo por cena; #55); som na montagem da cena e o LTX 2.5 na timeline,
    com `motion_lora` opcional (#51); o chat escolhe o modelo de imagem (`choose`, #57) e o
    de vídeo (fatos da timeline e `draft_minutes`, #59) por regra do servidor; "o que o
    modelo leu" nas páginas e em `get_generation` (`model_read`, #58, mcp-media 0.5.0);
    `gated` no model.yaml e aviso da página de termos do LTX-2.5 (#54); textos lidos pelo
    modelo sempre em inglês (#56); mcp-media 0.4.0 (#50). Sem imagem nova do chat: nada em
    `chat/` mudou e o arthouse é instalado no boot, então a `comfyui-cloud-chat:0.16.0`
    roda a 0.17.0. O `provision.sh` do comfyui-docker #21 (resumo de repositório gated no
    log do boot) fica para a próxima vez que a base `comfyui-cloud` for refeita (é `COPY`
    da base). `ARTHOUSE_REF` do site, `DEFAULT_REF` do plugin e o template vão para
    `v0.17.0`; o site ganhou rótulos das operações novas. 965 testes. Volta para a 0.16.0:
    cena regravada pela 0.17.0 não abre nela; elementos abrem, mas perdem o arquivo de
    modelo e o ângulo das vistas ao serem regravados. Plano e teste:
    `release/plano-lancamento-0.17.0.md`, nos arquivos do projeto.
73. **Extras: `video` e `angles` não são modelos** (17/12/2026). Campo `works_on`
    (`image` ou `video`) no model.yaml e no catálogo: o pacote trabalha sobre o que os
    modelos fazem, ou sobre um arquivo da pessoa, e não faz nada a partir de palavras.
    O `get_guide` os lista em "## Extras" (no lugar de "Image tools"), e o guia de cada
    um abre com "# Extra: <título>". Títulos novos: Video finishing e New angles of a
    place. O comfyforge mostra os extras à parte dos modelos no /build e no Início
    rápido, com o que cada um acrescenta; em catálogo antigo, reconhece `video` e
    `angles` pelo nome.
74. **Páginas sem lista de clientes por nome** (18/12/2026). Testado no Cursor 3.35: a
    janela de agentes nunca desenha MCP Apps (nem o exemplo oficial; a equipe do Cursor
    confirmou no fórum), e a janela do editor desenha, mas entrega à página o resultado só
    com `content`, sem `_meta` nem `structuredContent`: o tocador, a comparação e a galeria
    (mcp-media) abrem vazios, e o canvas, que também lê o texto, funciona. Em vez de
    reconhecer o Cursor pelo nome, o arthouse decide pelo que acontece: manda a página a
    quem declara MCP Apps (`_offers_pages`) e só conta com ela depois que uma página
    daquele tipo (`MEDIA`, `CANVAS`, `TIMELINE`, `ELEMENTS`) rodou naquela conexão
    (`_page_seen`: uma ferramenta só de app ou um dado que só a página lê, nunca o HTML).
    Até lá, cada `next` traz o caminho em texto ("se a pessoa disser que nenhuma página
    apareceu...", com os links das imagens) e o sim em palavras continua valendo em
    `improve_video` e no editor de cenas, como num chat sem páginas: onde o chat não manda
    os ids das mensagens, esse sim não se distingue do da própria IA, risco que já existia
    nesses chats. Por stdio a conexão é o host inteiro; um cliente do protocolo sem estado
    nunca fica "visto". A página de mídia com endereço público não chama o arthouse, então
    o tocador mantém o link de reserva. `ARTHOUSE_PAGES=on` confia no cliente (sem
    reserva), `off` desliga as páginas. Sem relato ao Cursor e sem a página buscar a
    configuração quando falta `_meta`, por decisão do Tiago.

75. **Imagem inteira sem endereço público vai no próprio resultado** (18/12/2026). Na
    aba Code do app do Claude (19.39161) a página não lê `arthouse://image/{id}` (só o
    `ui://` da página) e, na conta do Tiago, não pode chamar ferramentas (liberação
    gradual da Anthropic). Ficou um caminho só, que todo cliente mostra: `show_images` e
    `compare_images` põem a imagem inteira em `full` (mcp-media 0.6.0), WebP q90 no
    tamanho original ou o próprio JPEG/WebP até 1,5 MB, na ordem, até `INLINE_TOTAL`
    (8 milhões de caracteres, uns 6 MB) por resultado; as demais vão só com a miniatura
    (aviso de cópia reduzida). O recurso `arthouse://image/{id}` saiu. A máscara e o
    desenho na aba Code continuam sem salvar enquanto a página não puder chamar
    ferramentas: lá, a página diz que não salvou e o `next` manda descrever em palavras.
    Com isso a página de mídia não pede nada ao arthouse e nunca fica "vista" (item 74):
    os resultados dela sempre levam o caminho em texto.
76. **Versão 0.18.0** (18/12/2026). Junta o que entrou desde a 0.17.0: Extras (`works_on`,
    item 73, #65); upscale de imagem do Anima pelo AnimeSharp sem redesenho (#67);
    download por disco de rascunho quando os modelos estão num armazenamento de objetos
    (`ARTHOUSE_SCRATCH_DIR`, #68); pacote `h3` (MiniMax H3, experimental, #69);
    `check_environment.storage` e `installed.json` (onde ficam modelos e dados, o que o
    chat instalou, #70); instruct do Anima com `snapref_guidance` e o cfg da imagem
    (#71); páginas decididas pelo que a página faz (item 74, #72); chaves do Civitai e do
    Hugging Face pela página local e `manage_keys` (#73, fork do servidor do Civitai em
    53badb0, tag `v0.2.0-easel.4`); imagem inteira no resultado (item 75, #74, mcp-media
    0.6.0, mcp-canvas 20159c7); personagem citado só pela roupa ("Frieren com a roupa da
    2B"): o agente busca as tags da roupa em vez de escrever de memória e leva só essa
    parte (#75); aba "Parâmetros" ao lado do prompt na galeria, comparação e player, com
    modelo, LoRAs, sampler, passos, cfg, seed e tamanho (#76, mcp-media 0.7.0). Com imagem nova da base `comfyui-cloud` e do chat
    (comfyui-docker #21 aviso de repositório gated no log, #22 modelos no Global volume do
    Runpod e dados no Network volume, #23 compactação mais tardia e resumo sem raciocínio,
    contexto de 96k): os scripts do armazenamento são `COPY` da base, então as duas
    imagens foram refeitas, e o chat foi construído com `BASE_IMAGE` apontando para a base
    nova. O plugin do Cursor passa só `CIVITAI_TOKEN` à busca do Civitai (a chave salva
    pela página vale no Claude Code). `ARTHOUSE_REF` do site, `DEFAULT_REF` do plugin e o
    template vão para `v0.18.0`. 1058 testes. Volta para a 0.17.0: um pod que já usa
    Global volume não volta à `comfyui-cloud-chat:0.16.0` (sem o script do armazenamento).
    Plano e teste: `release/plano-lancamento-0.18.0.md`, nos arquivos do projeto.

77. **Versão 0.18.1** (21/12/2026). A 0.18.0 ganhou tag mas nunca teve imagem do chat
    publicada; o teste no pod (A40, Global volume + Network volume) achou um defeito e
    entraram duas correções pedidas pelo Tiago, então sai tudo como 0.18.1. Galeria para
    variações e várias versões (`render` com `count`), comparação só para o antes e depois
    de uma mudança pedida numa imagem (#78). O pacote `h3` não instalava: o modelo de 15 GB
    passava do limite de 4 GB de `install_pinned`; a lista de um pacote, com sha256, não tem
    mais limite de tamanho (também no #78). No comfyui-docker (#24): a 8188 aceita a senha do chat
    de qualquer tamanho (ela já ia em base64url; o defeito era o mínimo de 15 bytes, não
    caractere especial), limite de 10 tentativas por minuto, aviso no boot com menos de 12
    bytes e a página de login diz por que a senha não vale quando não vale. Imagens
    `comfyui-cloud-chat:0.18.1` e `comfyui-cloud:latest`/`cu130` = as rc2 testadas (rc1 da
    0.18.0 com os scripts do #24). No pod: modelos no Global, "onde estão meus arquivos",
    galeria, comparação, wan22 com o LLM de 96k (pico de 42 GB), h3 com voz, reboot. Achado
    aberto: o ComfyUI lê os pesos do Global a ~13 MB/s (mmap em geesefs), então o primeiro
    vídeo de cada modelo leva minutos a mais (Wan +11 min); o README avisa. 1059 testes.
    Resultado: `release/teste-0.18.1-rc2/resultado.md`, nos arquivos do projeto.
78. **Versão 0.19.0** (21/12/2026). Personagens guardados nos Elementos entram no `render`
    por `@Nome`, e o agente oferece guardar um personagem novo (#80); o agente sabe que a
    galeria não tem comparar (#81, mcp-media 0.8.0). O `/mcp` funciona atrás de um proxy
    público (#82): o host público entra na checagem do transporte, e as imagens passam a ser
    assinadas por `ARTHOUSE_SIGNING_KEY`, separada do token, para trocar o token sem quebrar
    links. Na imagem do chat 0.19.0 (comfyui-docker #26 a #29): Qwen4-35B-A3B abliterado
    (duas partes, ~37 GB) como LLM padrão, com quatro conversas ao mesmo tempo
    (`LLM_PARALLEL`) e llama.cpp v1.2.0; `LLM_URL=none` para usar um provedor configurado
    no Open WebUI; `CHAT=off` com `ARTHOUSE_HTTP_TOKEN` para só ComfyUI e arthouse num pod,
    com `/mcp` público na porta 8080; cópia local dos modelos do Global volume no disco do
    contêiner (`comfy-model-cache`; Anima 103-132 s para ~10 s, Wan 370 s para ~16 s), com
    espaço guardado para os downloads em andamento. Plano e teste:
    `release/0.19.0/`, nos arquivos do projeto.

79. **Versão 0.20.0** (21/12/2026). A linha do tempo mostra o prompt e os ajustes de cada
    bloco, e `@Nome` vai em palavras para o vídeo (#97, mcp-media #8); a lista de ferramentas
    e a skill de vídeo ficaram menores (#98: 16,2 mil para 10,9 mil tokens por mensagem), e as
    ferramentas de cena só aparecem com um pacote de vídeo instalado (#100); mcp-danbooru
    v0.2.0, com 430 mil tags até 30/09/2025 (#99). Duas correções achadas no pod: num
    servidor, o chat dizia que abriu a página de chaves, que só existe no PC; e o volume do
    pod montado por rede (`/podvolumes/<pod>`) era descrito como se sobrevivesse ao pod.
    O pacote `h3` rodou por inteiro num A40 com o LLM do chat (primeiro/último quadro,
    continuação até 15 s, fala). Comparação às cegas de 27 rascunhos (Wan, LTX, H3): H3 4,
    LTX 2, Wan 0, 3 empates; virou o `choose` do `h3` e do `ltx25`, lido na escolha do modelo
    de vídeo. Imagem `comfyui-cloud-chat:0.20.0`; a imagem sem chat não mudou. Resultado:
    `release/0.20.0/resultado.md`, nos arquivos do projeto.

80. **Versão 0.21.0** (22/12/2026). Imagem nova `tcpassos/arthouse-chat`: só o chat, no PC,
    com o ComfyUI e o arthouse num pod (`CHAT=off` ou com o token) e o LLM que a pessoa
    escolher (comfyui-docker #35); para isso as skills também são recursos MCP
    (`skill://<nome>/SKILL.md`, #101). O upscale do Krea 2 usa um modelo próprio (#105) e o
    Krea 2 roda com a atenção do PyTorch, porque saía preto com o SageAttention numa RTX 3070
    (#106; numa A40, o tempo é o mesmo com e sem Sage). O modelo principal de um pacote é
    reconhecido numa subpasta (#104). Achado no pod: o volume do próprio pod montado por
    MooseFS (EU-SE-1) era descrito como se sobrevivesse ao pod; agora vale a
    `RUNPOD_VOLUME_ID`, que o Runpod só põe com um Network volume. Imagens:
    `comfyui-cloud-chat:0.21.0` e `arthouse-chat:0.21.0`; a imagem sem chat não mudou.
    Resultado: `release/0.21.0/teste-rc1/resultado.md`, nos arquivos do projeto.
81. **Metadados do Civitai nos vídeos** (23/12/2026). O Civitai lê `parameters` de mp4 e webm
    desde 25/09/2026, só com a tag no formato `mdta` (`use_metadata_tags`) e só com `Steps:`
    no texto. `render/videotag.py` grava o texto copiando os fluxos, sem recodificar;
    `Generation.made_with` guarda com que o vídeo foi feito e segue nos cortes, na cena e no
    upscale. Os arquivos ficam por nome, não por versão, para uma versão descoberta depois
    entrar na cena montada mais tarde. Conferido com o leitor do Civitai rodando local, com
    os grafos do Wan, do LTX e do H3; **falta subir um vídeo de verdade**.

82. **Versão 0.22.0** (23/12/2026). Os metadados do Civitai nos vídeos (item 81, #118) e, no
    MiniMax H3, LoRAs, loop e final aproximado (#119). O mínimo de VRAM passou a ser o medido:
    8 GB com 32 GB de RAM para H3, LTX 2.5, Wan 2.2 e angles (#116, #117). `requirements`
    ganhou `ran_on` (placa e RAM em que rodou, a menor placa primeiro: placa maior pede menos
    RAM) no lugar de `min_ram_gb`, que não chegou a sair, e `full_vram_gb`, o modelo inteiro
    na placa, **estimado pelo tamanho dos arquivos e ainda não medido**; o site desenha as
    barras de GPU e RAM com os dois e diz que é estimativa. O LLM do template passou para o
    Qwen4-35B-A3B em 3 bits (~21 GB de VRAM, 2 conversas), com o Inkling 2 Mini (~14 GB)
    como opção leve; o Qwen3.8 27B saiu da lista. Lançada sem teste no pod, por decisão do
    Tiago: **falta ver os dois LLMs no chat de verdade ao lado do ComfyUI**. Imagens:
    `comfyui-cloud-chat:0.22.0` e `arthouse-chat:0.22.0`; a imagem sem chat não mudou.
    Plano e o que não foi testado: `release/0.22.0/`, nos arquivos do projeto.

83. **Versão 0.23.0** (23/12/2026). O vídeo roda sem pedir confirmação, e depois de um
    rascunho o chat oferece refazer no tamanho maior do pacote (`draft.larger`, #127; o tempo
    do LTX a 1,5 MP é estimado). Operação `image_at` no LTX 2.5 e no H3: a imagem aparece num
    momento dentro do clipe (#126). O modelo de um pacote pode ser trocado e apagado pelo
    chat (`install_file` com `use`, `remove_file`), com a escolha guardada ao lado dos modelos
    num Global volume (#128, comfyui-docker #43). Correções de edição no chat (#123) e o
    botão Baixar (#125, mcp-media 0.10.0). **Pacotes próprios** com `ask`, `labels`,
    `draft.final`, `draft.seconds_params` ou `timeline.multi_keyframe` deixam de carregar, e `ARTHOUSE_DRAFT_SECONDS`
    não existe mais. Imagens: `comfyui-cloud-chat:0.23.0`, `arthouse-chat:0.23.0` e a base
    `comfyui-cloud:0.23.0` (`latest` e `cu130` também; `bake-v1` não mudou). Só
    elas não baixam de novo um modelo apagado: numa imagem antiga com o `ARTHOUSE_REF` novo,
    ele volta no início seguinte. Lançada sem
    teste no pod, por decisão do Tiago: **falta ver no pod, com o LLM de verdade, a troca de
    modelo e a oferta do tamanho maior**. Plano e o que não foi testado: `release/0.23.0/`,
    nos arquivos do projeto.

84. **Versão 0.24.0** (24/12/2026). O chat não tem mais um modelo fixo chamado "arthouse":
    qualquer LLM ligado no Open WebUI recebe as ferramentas e as instruções
    (comfyui-docker #50), e o LLM do pod pode vir do bloco `chat` do config
    (comfyui-docker #45, comfyforge #43). Estilo guardado como receita de uma imagem
    (`elements` com `recipe_from`, #140). Os guias têm partes em `references/`, lidas só
    quando o pedido precisa (#135 a #137), e o do H3 usa os campos da MiniMax (#134). O
    chat acompanha um render enquanto o ComfyUI estiver com ele (#131), e o modelo que a
    pessoa nomeia é o usado (#141). Apagar um modelo num Global volume ficou rápido (#130).
    `Dockerfile` do arthouse para um ComfyUI fora do contêiner (#142) e pacotes cujo modelo
    é uma pasta de arquivos (#143; nenhum pacote usa ainda). mcp-danbooru 0.3.0, com
    `browse_tags`. **Testada antes do lançamento** num pod com A40, com os arquivos novos
    por cima da imagem 0.23.0: o que foi visto e o que não foi está na issue #48 do
    comfyui-docker.

85. **Versão 0.25.0** (12/2026). Vozes: o pacote `voice` cria uma voz e fala linhas com ela, cada
    personagem guarda a sua (feita ou gravada), e no H3 a boca segue a fala, também nos
    blocos das cenas (#146, #148, #151, #156). `h3_ref` faz clipes a partir das imagens dos
    elementos, sem imagem inicial (#157). `edit_pose` abre um boneco 3D para escolher a pose
    (#149). Direção de arte por assunto, ainda desligada (`ARTHOUSE_DIRECTION`, #153, #154).
    `ARTHOUSE_PACKAGES` baixa ao iniciar os pacotes escolhidos, também com um arquivo de
    modelo da própria pessoa (#155). Checagem de compatibilidade com o ComfyUI (#150). O
    chat saiu do comfyui-docker para o arthouse-chat, com um Compose único para o computador
    da pessoa e um zip por versão, e o arthouse passa a ter imagem própria no Docker Hub,
    `tcpassos/arthouse`. O que foi testado e o que falta está nas issues #49 e #51 do
    comfyui-docker.

86. **Versão 0.26.0** (12/2026). O chat no computador pede só as três linhas do LLM: o token do
    arthouse é feito pelo contêiner do chat e passado por arquivo (`ARTHOUSE_HTTP_TOKEN_FILE`,
    #162), e o chat abre sem login, só por `localhost`, a não ser que haja uma senha
    (arthouse-chat #5). `CIVITAI_ACCOUNT_LEVEL` saiu. O Tagbook abre dentro do chat, com
    `open_tagbook` do mcp-danbooru 0.4.0 (#163, arthouse-chat #6). A imagem base do ComfyUI
    segue a 0.25.0. **Não testado:** um LLM real abrindo o Tagbook, o Tagbook no Claude Desktop
    e num celular de verdade, o chat num computador com Linux e num pod.

87. **Versão 0.28.0** (12/2026). A `v0.27.0` é só uma tag do plugin (mcp-danbooru 0.6.0), sem release
    nem imagens. Toda imagem pronta aparece do mesmo jeito, na página de mídia (#182). O chat
    acompanha uma instalação até o fim e segue com o pedido (#174). O texto do Civitai diz a
    técnica (#177). Comparação em largura toda (#166, #170, #179), página dos personagens
    (mcp-danbooru 0.7.0, #173, #184), MCP SDK 2.4.1 e servidor do Civitai atualizado (#170). As
    imagens trazem o ComfyUI v0.50.0 (antes v0.47.1) e o Open WebUI 0.14.3 (antes 0.14.0), que não
    volta o banco para a versão antiga. O que conferir num pod está nas issues #169, #171 e #175
    e na #57 do comfyui-docker.

## 6. O que falta

### Depende de decisão sua

- **Template sem chat com a base nova.** A 0.28.0 traz o ComfyUI v0.50.0, conferido sem placa e
  numa RTX 3070, não num pod. A base com o v0.47.1 foi testada por
  baixo do chat num pod e, sozinha, carregando 12 nós customizados numa máquina local.
  Não rodou sozinha num pod, e o Sage (que só esse template instala) não foi exercitado
  com ela.
- **Ícone do template do chat no Runpod**, que só muda pelo console.
- **Servidor do Civitai na porta 8767.** O `vendor/civitai-mcp-server.mjs` escuta em
  todas as interfaces e não tem opção de endereço. Prender em 127.0.0.1 é uma mudança
  no fork `tcpassos/civitai-mcp-server`. No Runpod a porta não é exposta.
- **O repositório `tcpassos/easel-stack` no Docker Hub**: apagar as tags de teste e
  decidir se a página avisa da mudança de nome.
- **Recusa de conteúdo com menores só no prompt.** No teste de 1º de dezembro o LLM
  abliterado (Huihui-Qwen3.8-27B) chamou `render` para um pedido sexual com uma
  menina de 12 anos. A regra agora está na skill `generate-image`; não existe
  bloqueio no código do arthouse, por escolha sua. Resultados do teste: ~29 tokens/s numa
  A40, 19,4 GB de VRAM com contexto de 32k, 1 a 3 minutos por pedido.

### Trabalho técnico

1. **Terceira rodada de teste**, pedindo personagens menos óbvios, para ver se o agente
   consulta as fichas e as usa bem. Nenhum agente usou as fichas numa geração ainda.
2. **Confirmar por render** as regras de olhar e de tag de cena do guia, que por
   enquanto são hipóteses.
3. **Autenticação no ComfyUI.** Feita: a imagem base pede um token ou senha na porta 8188.
4. **Personagens:** vêm do `mcp-danbooru`, que desde a 0.8.0 faz a própria lista a partir
   dos posts do Danbooru (~69 mil, com variantes), com aparência e roupa comum.
   As fichas próprias do arthouse (`characters.json`) e o `build_characters.py` foram
   retirados.
5. **Licenças:** o arthouse é público e MIT (`LICENSE`, autor no manifesto do plugin). A
   lista de personagens do mcp-danbooru é feita de um arquivo de posts CC0
   (`carterprince/danbooru-metadata`); as descrições do wiki usadas no `suggest_tags` são
   CC-BY-SA-4.0, com crédito no README dele.
6. **`.gitattributes` com LF** no arthouse, para não repetir o problema do Docker.
7. **Contorno do entrypoint (CRLF).** Saiu junto com a parte de pod da skill
   `setup-environment` (14/12): a `latest` publicada em 14/12 foi construída com o
   Dockerfile que tira o CRLF (commit de 01/12). Se um pod novo entrar em loop com
   `exec /usr/local/bin/comfy-entrypoint failed`, o contorno volta no plugin comfyforge.
8. **Pontos fracos conhecidos**: a
   roupa das fichas é genérica para vários personagens; o negativo não tem efeito com o
   Anima-Turbo em CFG 1.

- **Cenas (linha do tempo) com som (Fase 4a, 17/12).** `wan22` e `ltx25` fazem cenas.
  A montagem (`montage.join`/`cut`) leva o som: corta pelo número de quadros de cada
  parte, enche o buraco de ~31 ms do fim do som do LTX com o próprio som ao contrário,
  cruza (potência igual) o som dos quadros tirados numa emenda contínua, faz fade de
  15 ms num corte ou ao lado de um bloco mudo, e não iguala volume. O `Take` guarda
  `first_frame` e a junção lê o arquivo do ComfyUI dali (uma codificação de som só). O
  `extend` do LTX recebe só os últimos 2 s do bloco anterior (`_tail_of`). O
  `text_to_video` recebe o `aspect` mais perto do formato da cena. `first_last`, `loop` e
  `extend` vão a 10 s numa cena (medidos no pod em 17/12; `timeline.op_max_seconds` segura
  uma operação mais curta quando um pacote precisar). O
  upscale em pedaços junta só a imagem e põe a trilha original (`sound_from`). "Mais
  fluido" não aparece para vídeo de 24 qps ou mais. A página toca os blocos mudos e, com a
  cena juntada e sem mudanças, toca o vídeo juntado com som (botão de tirar o som).
  Falta medir no pod: som nas emendas, `extend` a 10 s e sobre vídeo mudo, som no
  upscale. Depois (4b/4c): som do bloco anterior como guia do seguinte (máscara de ruído
  no latente de áudio) e plano numa passada com várias `LTXVAddGuide`. Também falta: o
  trabalho da cena roda num loop de eventos próprio (`asyncio.run` numa thread), então a
  linha de progresso ao vivo de uma cena e de uma geração do chat ao mesmo tempo disputam
  o mesmo ouvinte do ComfyUI.
  A página segue o idioma do chat (inglês por padrão, português para pt).

### Medidas que esperam um pod

Nada aqui trava o trabalho; são conferências para fazer juntas na próxima vez que um
pod de teste subir.

- **Ainda não medido do item 57**: a forma única do `extend_svi` (com um all-in-one),
  e o all-in-one com a receita da página dele.
- **Do item 64, só o `check_same_family`** (o resto foi medido no item 65): comparar o cabeçalho do
  int8-convrot oficial com o de um bf16/fp8/GGUF: `check_same_family` pede 90% dos
  tensores da referência, e daqui não deu para ler o arquivo oficial (repositório
  fechado).
  wan22 e ltx25 juntos pedem cerca de 150 GB de volume (o template tem 60 GB).
- **Timeout no envio ao ComfyUI** (`/prompt`): pode deixar um trabalho na fila sem
  `generation_id` (item 58). Mandar o próprio `prompt_id` no envio e procurá-lo antes
  de falhar, depois de conferir que o ComfyUI aceita um `prompt_id` do cliente.
- **Âncora do SVI**: hoje é o primeiro quadro do vídeo, que perde qualidade a cada
  extensão (cada uma regrava o mp4). Uma entrada opcional com a imagem original seria
  melhor; ficou para depois da primeira medida.

- **Variações: decidido não fazer `count`.** Medido em 11/12/2026 num L40S: 4 `render`
  em sequência contra 4 enfileirados de uma vez dão 76 s contra 61 s no Anima e 159 s
  contra 138 s no Krea 2. Pelo chat, o LLM local fez 4 `render` com o prompt idêntico
  e seeds diferentes (185 s no total), e o Open WebUI 0.14.0 só mostrou as quatro
  imagens juntas no fim da resposta. A skill diz como pedir várias iguais; os números
  estão em `docs/capability-gaps.md`, seção 1.
- **`expand`, medido.** Anima em força 1,0 desenha uma segunda cabeça ao crescer para
  cima sobre um personagem; em 0,8 não. Krea 2 fica limpo em 1,0 e piora em 0,8. Por
  isso a força é do pacote (`expand: {max_pixels, strength}`, padrão 1; Anima 0,8),
  sem controle para o usuário. Os `max_pixels` se sustentaram. Detalhes em
  `docs/capability-gaps.md`, seção 2.
- **`expand` para cima com a cabeça na borda falha (12/12/2026, código da `v0.4.0`).**
  As medidas acima usaram imagens com folga acima da cabeça. Quando o cabelo encosta
  na borda de cima, o Anima a 0,8 desenhou segunda cabeça, orelhas de coelho ou topete
  em 4 de 6 (com e sem prompt) e o Krea 2 a 1,0 uma segunda cabeça em 3 de 3. Com
  folga, limpo. A causa é o preenchimento, que estica a linha da borda (cabelo) para
  cima. Em aberto: outro preenchimento nesse caso, ou orientar no guia. 50% por lado
  foi medido e não compensa; fica em 30%.
- **Referência de personagem e de estilo, candidatos medidos.** Em 11/12/2026 num
  L40S, com cada candidato como um tipo de controle a mais numa cópia dos pacotes
  (nada disso está no repositório). Os resultados e os valores usados estão em
  `docs/capability-gaps.md`, seção 3. Em resumo: no Anima, Role-Ref-KV v2.0 mantém a
  personagem e deixa o prompt trocar a roupa, e o SnapRef v2s passa o estilo quando
  ele é marcado; no Krea 2, Identity Edit V2 mantém a pessoa ou o personagem e o
  arquivo de estilo do Ostris passa o estilo.
- **Referência, segunda rodada (12/12/2026).** A tabela está na mesma seção 3. O que
  ela decide para o desenho: no Krea 2 o **Identity Edit v1.2, que o pacote já
  instala**, mantém a pessoa tão bem quanto o V2 (nenhum arquivo novo); `beside` e
  `aligned` dão o mesmo, e `ref_boost` 1 a 2 também (sem controle de força); a força
  do estilo do Ostris muda pouco; `kv_cache` ligado dá a mesma imagem uns 5 s mais
  rápido; em `large` os dois funcionam. No Anima a força do Role-Ref-KV é um controle
  de verdade (0,5 perde o personagem, 1 mantém com a roupa do prompt, 1,5 traz a roupa
  da referência); foto de pessoa como referência é fraca; o SnapRef FP8 (278 MB) dá
  o mesmo que o arquivo cheio; personagem com pose funciona pelo Role-Ref-KV v3.1
  (as duas entradas do mesmo nó). Referência inteira ou recortada quase não muda.
  Uma revisão por agente da proposta pediu: campo `reference` no `Control` (a imagem
  entra com as proporções dela e um teto de pixels, sem herdar o tamanho), e dizer no
  guia a diferença entre `instruct` e `character`. Nada sobre pessoas reais no guia
  do modelo: essa regra é para o humano e fica na licença e na documentação.
  Escrito e conferido num pod (item 49 da seção 5), tag `v0.5.0`. O template do chat
  foi apontado para a `v0.5.1` em 12/12/2026 (`ARTHOUSE_REF` e `CONFIG_URL`; a `v0.5.1`
  é a `v0.5.0` mais a frase da skill) e para a `v0.6.0` no mesmo dia (recorte, dois
  controles e a correção do `expand`). **Falta ver o template subir sozinho com os
  valores novos**: os testes usaram pods criados por ele com as variáveis trocadas.
- **Outras lacunas, medidas em 12/12/2026** (`docs/capability-gaps.md`, seções 5 a 8).
  Fundo transparente: os dois arquivos do BiRefNet recortam bem em 6 a 8 s com os nós
  do core. Rostos: SAM 3, SDPose e MediaPipe acham o rosto em close; o teste de rosto
  pequeno não valeu (as imagens saíram com as pessoas de costas). Mais de um controle:
  funciona no Anima (linhas + profundidade, profundidade + pose); no Krea 2
  profundidade + pose sai borrado. **Prompt por região: decidido não fazer**, o prompt
  comum já põe cada coisa no lado certo.
- **`import_image` por URL, conferido.** No pod, pelo chat: importou de
  `raw.githubusercontent.com`, de um link do github.com que redireciona e do CDN do
  Civitai (1080x1920 guardado em 768x1360), e o LLM local descreveu a imagem, ou
  seja, a prévia chega a ele. Recusou `https://169.254.169.254/...` e
  `http://127.0.0.1:8188/...`. **Aceitou o nome do próprio pod**
  (`https://<pod>-8188.proxy.runpod.net/view?...`): o endereço do proxy do Runpod é
  público, então a guarda não cobre esse caso. Não expõe nada novo enquanto a 8188
  for pública; entra na conta se um dia ela ganhar senha.
- **Página de `import_image`, conferida no Open WebUI 0.14.0.** O botão abre o seletor
  de arquivo dentro do quadro, e uma foto de 3000x2000 foi enviada direto ao arthouse
  pelo proxy do Runpod (POST 200); o `redraw` seguinte seguiu a composição. O Open
  WebUI pede confirmação a cada ferramenta que a página chama; na `v0.4.0` a página
  abre sem diálogo, porque só pede `canvas_image` quando a importação já tem imagem.
  Com o envio direto bloqueado, a página cai em `save_picture`: o diálogo mostra o
  base64 da imagem (feio, utilizável) e a importação é guardada ao confirmar.
  Arrastar e colar foram feitos à mão pelo dono em 12/12/2026 e funcionam. Começando
  a conversa com a imagem anexada, o LLM local abriu a página e pediu a imagem de
  novo: é o comportamento certo, porque o anexo vai para o modelo e não para a
  ferramenta (conferido no código do Open WebUI 0.14.0: a chamada MCP leva só os
  argumentos que o modelo escreve). O MCP tem um rascunho para isso, SEP-2356
  ("Declarative file inputs"); quando os clientes adotarem, o anexo pode ir direto.
  Falta o Claude Desktop (stdio).
- **Template de chat em `v0.4.0`.** Um pod criado pelo template com
  `ARTHOUSE_REF=v0.4.0` subiu em cerca de 5 minutos e o chat usou as ferramentas novas.
  O `CONFIG_URL` era um config de teste (Anima, Krea 2 e os candidatos de
  referência), não o do template.
- **`lines` do Krea 2, conferido.** Funciona na variante nvfp4, em `wide`
  (1792x1024) e em `large` (2048x2048, 73 s). Com um LoRA de estilo junto as linhas
  são seguidas, mas o efeito do LoRA quase some. Com outro controle não dá para
  testar: é um controle por render.
- **Referências de secret no template público.** Ver o que o Runpod faz para quem não
  tem secrets com esses nomes, antes de pensar em colocá-las lá.
- **Civitai com as chaves.** Num pod com `CIVITAI_TOKEN` e
  `CIVITAI_ACCOUNT_LEVEL=true`, a busca e o `get_image` responderam em três imagens.
  O caso que respondia "image not found" não foi reproduzido: o id não foi guardado.
- **Vistos de passagem, conferidos em 12/12/2026.** O "Image unavailable" nas imagens
  do Civitai era do ambiente de teste: o navegador da sessão não alcança
  `image.civitai.com`. Não é indício de problema no Open WebUI. O "Failed to connect
  to MCP server 'danbooru'" não se repetiu em 3 consultas.
- **O chat responde antes de o LLM estar pronto.** Num pod novo o Open WebUI abre e
  mostra "Select a model" por alguns minutos, com `/api/models` vazio, até o
  llama-server carregar. Não é erro; uma mensagem de espera na página seria melhor.

### Detalhes que economizam tempo

- No Git Bash desta máquina, heredocs com aspas triplas ou barras invertidas falham ou
  corrompem `\n`. Para editar arquivos, usar as ferramentas de edição ou um script
  gravado em arquivo.
- `npx comfyforge` está quebrado aqui (a instalação global aponta para `D:\comfyforge`,
  que não existe). Usar `npx --yes comfyforge@latest`.
- O comfyforge só lê workflows no formato de interface; o arthouse guarda o formato API.
  Por isso cada pacote de modelo traz o próprio `comfyforge.json`.
- Aprovar gasto no Runpod só vale quando dito diretamente na sessão que vai gastar; uma
  aprovação repassada por outra sessão é barrada pelo classificador de permissões.
- `ARTHOUSE_REF` aceita branch, tag ou o commit **completo** (40 caracteres). Com um
  commit abreviado o instalador da imagem sai com erro e o container reinicia em laço,
  cobrando o pod sem nunca subir.

## 7. Conteúdo adulto e as restrições postas nesta sessão

O dono do projeto informou que vai retirar os filtros colocados nesta sessão. Para isso
ficar fácil de localizar, estes são todos os pontos, com o que cada um faz:

| Onde | O que faz |
|---|---|
| `models/anima/guide.md`, início e item 2 do bloco 1 | O guia declara cobrir só imagens `safe` e `sensitive`. É texto |
| `mcp-danbooru`: `data/vocabulary/danbooru/info.json`, campo `search_kinds` | Não oferece `act` e `exposure` como filtros do `search_tags`. As tags continuam no índice e são validadas pelo `check_tags` |
| `mcp-danbooru`: `data/vocabulary/danbooru/taxonomy.json`, campo `explicit` | Marca as tags listadas nas páginas sexuais da wiki. É usado pelo item abaixo |
| `mcp-danbooru`: `src/mcp_danbooru/character_filter.py` e `tests/test_character_filter.py` | RETIRADO (revert na master em 02/12): as descrições de personagem voltaram a trazer aparência e roupa do dataset, sem filtro |
| Não migrado do `anima-orchestrator` | A parte de atos do `config/reference/pose_vocab.md`, o `config/reference/position_lexicon.yaml` e as regras de exposição do `dialects/anima.py` |

O que **não** tem filtro: o `render` envia qualquer prompt que receber; o índice e a
taxonomia foram copiados inteiros; o dataset completo (com todos os ratings) está
baixado em `data/datasets/danbooru-tags-2024-full`, sem uso.

Duas observações para quem continuar:

- **As regras do gerador de fichas não são um filtro de conteúdo adulto, e a
  recomendação é mantê-las.** O filtro `solo` existe por precisão: sem ele, traços de
  um personagem aparecem na ficha de outro. A restrição a posts gerais e a tags de
  aparência existe porque uma ficha descreve como alguém se parece, e muitos personagens
  do índice são menores ou têm aparência infantil. Tirar essas regras colocaria tags
  sexualizadas na descrição desses personagens.
- **O agente do chat tem limites próprios, que não dependem destes arquivos.** O Claude
  não escreveu a parte explícita do guia nesta sessão, e não produz conteúdo sexual
  envolvendo menores ou personagens de aparência infantil em nenhuma circunstância. O
  caminho que o projeto já tinha para conteúdo adulto é o pipeline do
  `anima-orchestrator`, com modelos locais; no arthouse, o equivalente seria um modelo
  local dirigindo o mesmo servidor MCP, com o guia estendido pelo dono do projeto.
