# Proposta final: vídeo no arthouse com catálogo curado, LoRAs, checkpoints da pessoa e GGUF

> Desenho aprovado em 13 de dezembro de 2026; nada disto está implementado. A pesquisa
> que o sustenta está em `video-research.md`. Decisões do dono tomadas depois deste
> texto, que valem sobre as recomendações da seção 9: SageAttention pela flag global
> na imagem do chat (depois de comparar os pacotes de imagem), volume do pod em 90 GB,
> campo da pasta de modelos na configuração do plugin, e os quatro tipos de checkpoint
> com suporte, testando primeiro só o destilado. Quando este texto foi escrito o
> projeto ainda se chamava easel em parte do código; os nomes aqui já são os novos.

Este texto substitui as versões anteriores e não depende delas. Nada foi executado em GPU. O que foi lido em código ou em API pública está dito como fato; o resto está marcado **[não medido]** (precisa do pod) ou **[não verificado]** (precisa de uma leitura que ainda não fiz). Os textos que o servidor devolve são em inglês, como hoje; aqui aparecem traduzidos.

## O que mudou depois da revisão crítica

1. **Os valores da receita podem ir numa chamada de `run_workflow`, valendo só para ela;** `use_file` grava o que vale sempre para um checkpoint. É a regra que `render` já tem. Antes cada teste virava uma gravação permanente, compartilhada por todos os chats do pod.
2. **Quem lê a página do checkpoint é o servidor.** Ele extrai uma sugestão de valores e devolve só as frases de onde ela saiu. As duas páginas reais testadas levavam um LLM médio a um perfil errado.
3. **Os quatro tipos de checkpoint são suportados** (decisão do dono, posterior à revisão): par com LoRA de velocidade, par com a velocidade fundida, receita sem destilação e arquivo único, mais o GGUF. No começo só o destilado é testado; os outros três são testados no fim da implementação (seção 8).
4. **A LoRA de velocidade são dois nós fixos do grafo**, não um campo novo do pacote. Com força 0 o nó do core devolve o modelo sem alteração (lido em `nodes.py`).
5. **O perfil fica num arquivo próprio.** O registro atual sobrescreve a entrada inteira a cada gravação e apagaria o perfil.
6. **GGUF ficou mais caro e mais tardio:** o ComfyUI lista `.gguf` numa chave que o servidor não consulta hoje, as variantes só são declaradas depois de medidas, e o ComfyUI-GGUF fica declarado só nelas.
7. **As fatias foram refeitas:** de cerca de 28 para cerca de 46 dias (seção 8).

## 1. Ferramentas

São 18: as 17 de hoje e `run_workflow`. Nenhuma ferramenta, arquivo ou caminho de código recebe um grafo de fora dos pacotes; `add_workflow` não existe.

| Ferramenta | Mudança |
|---|---|
| `run_workflow(workflow, inputs)` | **nova**; só workflows cuja saída é vídeo |
| `use_file(kind, name, package, params)` | argumento `params` novo: grava o perfil de um checkpoint |
| `list_library(kind, query, limit, package)` | assinatura igual; esconde metades de baixo ruído e arquivos fixos do grafo; com um único arquivo restante, devolve `detail` |
| `install_file(url, kind, name, package)` | assinatura igual; limite de tamanho por tipo; devolve par e palavras de ativação; `.gguf` na fatia 2c |
| `get_guide(package)` | lista os workflows de vídeo; no guia do pacote, entradas, valores da receita e arquivo em uso |
| `get_generation`, `list_generations`, `check_environment` | assinatura igual; passam a tratar vídeo |
| `import_image` | guarda a imagem mesmo sem pacote de imagem instalado (uma máquina só com Wan precisa do primeiro quadro) |
| `render`, `edit`, `mark_area`, `sketch`, `connect`, as quatro da página | sem mudança, salvo recusar o id de um vídeo nomeando os workflows que o aceitam |

### 1.1 `run_workflow`

`workflow` é o nome que `get_guide` lista (`wan22.image_to_video`). `inputs` é um mapa plano; uma entrada de imagem ou vídeo recebe um `generation_id` e o servidor envia o arquivo ao ComfyUI. `inputs` é opcional no esquema para que um modelo que escreva `prompt=` fora do mapa receba a nossa recusa, e não um erro do pydantic.

Antes de qualquer envio ao ComfyUI, o servidor:
1. Encontra o workflow; nome desconhecido devolve os nomes que existem.
2. Valida as entradas e devolve todos os problemas de uma vez, com a chamada corrigida em `send`.
3. Confere se o workflow roda nesta máquina (seção 1.4) e, se não, diz o que falta pelo nome.

`send` tem uma forma só em todas as ferramentas: `{"tool": "...", "arguments": {...}}`. Ele só traz o que o servidor conseguiu preencher. Se há exatamente uma mídia recente do tipo pedido, o id entra; se há várias, a linha de erro manda perguntar à pessoa.

Outras regras:
- Texto vazio, `...` ou começando com `<` é recusado.
- Número fora da faixa é ajustado ao limite; a chamada roda e `notes` avisa, com o `help` da entrada.
- Id de uma mídia ainda renderizando: `send` é a chamada de `get_generation`.
- **Valores da receita** (seção 4.2) são aceitos em `inputs` e valem só para aquela chamada. O guia do pacote diz para só passá-los quando a pessoa pedir ou ao ajustar um resultado.
- Chave desconhecida: a recusa lista os nomes válidos com as faixas.

**Tempo.** Há um prazo único por chamada (100 s por padrão). Passado o prazo, a resposta é `running`, com `expected_seconds`: a duração da última execução concluída do mesmo workflow, com o mesmo arquivo de modelo, naquele ComfyUI. `get_generation` diz "chame de novo" enquanto o ComfyUI tiver o trabalho na fila ou em execução, leve o tempo que levar: esse tempo esperado só informa, não encerra a espera (até 23/12/2026 encerrava, e o primeiro vídeo grande do H3 parava aos 10 minutos de 12). A frase só vira "conte à pessoa e pare" quando o ComfyUI não responde, quando está executando e não manda nenhum evento há 15 minutos, ou 2 horas depois do envio. `render` e `edit` seguem a mesma regra.

**Trabalho perdido.** Só é marcado como falho quando `/history` não o tem, `/queue` não o tem e uma segunda leitura confirma. A geração guarda o endereço do ComfyUI que a recebeu. Um trabalho falho devolve `send` com a chamada original.

### 1.2 `get_guide` e `INSTRUCTIONS`

`get_guide()` tem duas partes. A de imagem é a de hoje e conta só os pacotes com `generate`. A de vídeo traz uma linha por pacote com workflow pronto nesta máquina, sem nomes de entradas: "wan22: vídeo a partir de uma imagem. Leia `get_guide(package="wan22")` antes de usar."

`get_guide(package="wan22")` devolve, com teto de 6 KB:
- uma linha de cabeçalho com o arquivo de modelo em uso e, se houver, os valores do perfil que diferem do padrão;
- por workflow pronto, uma chamada de exemplo e uma linha por entrada;
- os valores da receita com as faixas;
- o `guide.md` do pacote.

`INSTRUCTIONS` muda em três pontos:
- "passe o mesmo `package` a todas as outras ferramentas" vira "às ferramentas de imagem";
- entra: "`get_guide` também lista workflows de vídeo: leia o guia do pacote e rode com `run_workflow`. Um resultado `running` se coleta com `get_generation`; nunca rode de novo.";
- entra: "Para usar outro checkpoint de vídeo, chame `use_file`; ele responde com os valores que vai usar."

Docstring novo de `use_file`: "Faz de um arquivo instalado o que todas as chamadas seguintes usam, quando a pessoa pediu para usar esse arquivo. Para um checkpoint de vídeo, a resposta traz os valores da receita que o servidor encontrou para ele; passe `params` só para corrigir um valor que a pessoa ou a página deram, ou para gravar um ajuste que a pessoa aprovou. Um valor passado na própria chamada de `render` ou `run_workflow` vale só para ela. Sem `name`, volta ao padrão."

### 1.3 O resultado de um vídeo

```json
{"generation_id": "20261213-014502-k3f9", "status": "done", "workflow": "wan22.extend",
 "duration_seconds": 10.06, "fps": 16, "width": 832, "height": 480, "seed": 264244520,
 "model": "SmoothMix_I2V_v2_High.safetensors",
 "params": {"video": "20261213-014322-c3d4", "add_seconds": 5, "steps": 6, "high_steps": 3, "shift": 5, "speed_lora": 0},
 "notes": ["continuando com as LoRAs de …c3d4"],
 "video_url": "https://…/images/20261213-014502-k3f9.mp4?sig=…"}
```

- O vídeo fica atrás da rota assinada que já serve as imagens (`/images/`), reescrita para ler do disco em pedaços e atender `Range`.
- Junto vai uma **folha de contato**, feita pelo servidor com PyAV (dependência nova): quatro quadros pequenos e o último quadro grande, porque é dele que o próximo clipe continua.
- O mcp-canvas não tem player. Nos dois hospedeiros a pessoa vê a folha de contato e um link; sem endereço público (Claude Desktop por stdio) vem `video_path`, um arquivo no computador dela. O player dentro do Open WebUI é um extra a medir.

### 1.4 Verificador por workflow

Uma função, usada por `check_environment`, `run_workflow` e `get_guide()`. Ela monta o grafo com o arquivo em uso (porque o carregador muda com a extensão) e confere duas coisas: toda classe de nó existe no ComfyUI, e todo literal de uma lista de opções está na lista. Hoje a conferência lê os grafos como estão no pacote e não veria a falta do ComfyUI-GGUF.

`check_environment` passa a relatar por workflow. Também diz:
- se o ComfyUI foi iniciado com `--use-sage-attention` (o `/system_stats` devolve `argv`, lido no core v0.47.1);
- se o servidor lê o disco do ComfyUI (`ARTHOUSE_COMFYUI_MODELS_DIR`), porque disso dependem a seção 4.4 e `install_file`.

Um endereço de repositório só é dito quando está declarado em `custom_nodes` de um pacote nosso.

### 1.5 Skill e guia

- `skills/generate-video/SKILL.md` (teto de 4,5 KB, colada no prompt de sistema do pod) diz só o que vem antes de escolher um pacote: qual caminho, ler o guia, arquivos que faltam. O resto está em `src/arthouse/guides/video/` (texto principal com teto de 10 KB, e partes em `references/`), que o `get_guide` põe no guia de cada pacote que faz vídeo, sem nome de modelo: começar de uma imagem; um prompt por clipe; mostrar um clipe antes de continuar; para continuar, passar sempre o id mais recente; `running` quer dizer `get_generation`; numa recusa, enviar o que `send` traz; mudar um valor da receita por vez, e só depois de a pessoa comentar o vídeo.
- `models/wan22/guide.md`: como escrever movimento, tempos, e a tabela de ajuste da seção 4.5. Só pode ser escrito depois do pod.

## 2. Catálogo curado do Wan 2.2

| Workflow | Fatia | Nós fora do core |
|---|---|---|
| `wan22.image_to_video` | 1 | nenhum |
| `wan22.extend` (continua do último quadro; devolve o vídeo inteiro) | 1 | nenhum |
| `video.interpolate`, `video.upscale` | 3 | nenhum: `FrameInterpolationModelLoader`, `FrameInterpolate` e os nós SeedVR2 existem no core v0.47.1 |
| `wan22.extend_svi` | 3 | KJNodes (`WanImageToVideoSVIPro`, desde a versão 1.2.3; o core não tem nó de SVI) |

- Vídeo longo são chamadas repetidas de `extend`: três chamadas dão 81 + 80 + 80 quadros, 15 s. Se `extend` precisar de código específico no servidor, a proposta está errada e descobrimos na fatia 1.
- O SVI acrescenta 76 quadros por segmento, porque a junção sobrepõe 5. Os valores dele não são iguais entre as páginas lidas.
- **Arquivos da fatia 3.** Um workflow de acabamento só entra no catálogo se o arquivo de modelo dele existir em `.safetensors`. A pesquisa anterior recomendava um `.pth` para upscale; isso fica fora. Os nomes e tamanhos dos arquivos de interpolação e do SeedVR2 ainda não foram levantados **[não verificado]** e não estão na conta de volume abaixo.

### 2.1 O que fica fixo no grafo

Nós do core: dois `UNETLoader` (alto e baixo ruído), dois `LoraLoaderModelOnly` com a LoRA de velocidade, dois `ModelSamplingSD3`, `CLIPLoader` tipo `wan`, `WanImageToVideo`, dois `KSamplerAdvanced`, `VAEDecode`, `CreateVideo`, `SaveVideo`.

| Item | Valor inicial | Situação |
|---|---|---|
| Codificador de texto, VAE | `umt5_xxl_fp8_e4m3fn_scaled`, `wan_2.1_vae` | fixo; igual em todas as páginas de Wan 14B |
| Quadros e fps | 81 quadros, 16 fps | fixo |
| LoRA de velocidade | par `wan2.2_i2v_lightx2v_4steps_lora_v1_{high,low}_noise` do Comfy-Org | arquivos fixos; a força é um valor da receita |
| Passos e divisão | 4, metade em cada modelo | valor da receita |
| shift, sampler, scheduler | 5, `euler`, `simple` | valor da receita |
| cfg | 1 | padrão; ajustável para checkpoints sem destilação (seção 4.2) |
| Prompt negativo | sem efeito a cfg 1 | passa a valer quando o perfil do checkpoint tem cfg acima de 1 |

A comunidade não tem consenso sobre passos (4, 6 ou 8), shift (5, 8 em quatro páginas, ou 9) nem sobre a versão da LoRA de velocidade; os valores acima são o ponto de partida **[não medido]**.

### 2.2 Otimizações

| Técnica | Fato verificado | Proposta |
|---|---|---|
| SageAttention | `--use-sage-attention` é global (vale também para os modelos de imagem). O core faz `from sageattention import sageattn` e, se a flag está ligada e o import falha, encerra na partida | Ligar pela flag no pod, depois de medir. O grafo não leva nó de Sage |
| `ModelAttentionBackend` (core) | Oferece "comfy kitchen attention" (INT8; também `--use-ck-attention`), por workflow e sem wheel. Não seleciona Sage | Medir. Se ganhar sem perda visível, entra fixo no grafo: funciona igual nos dois hospedeiros |
| `VAEDecodeTiled` (core) | Baixa o pico de VRAM na decodificação | Medir o custo; candidato a ficar fixo por causa das placas de 12 a 16 GB |
| `--fast fp16_accumulation`, `--reserve-vram`, `--vram-headroom` | Flags do core | Medir ao lado do LLM (cerca de 20 GB de VRAM) |
| `--disable-smart-memory` | Até a imagem 0.28.0, o entrypoint base iniciava o ComfyUI com ela; ele repassa argumentos extras | Medir a troca entre os dois modelos com e sem ela |
| `TorchCompileModel`, `EasyCache`, `LazyCache` (core) | O primeiro desliga a VRAM dinâmica do modelo e a imagem não tem compilador; com 4 passos os outros quase não têm o que reaproveitar | Não usar agora |
| NAG | O `NAGuidance` do core provavelmente não age no Wan; o que funciona é `WanVideoNAG` (KJNodes) | Fatia 3, com o KJNodes, se a medição mostrar valor |

**O que isso quer dizer para a fatia 1.** O grafo só é congelado depois da sessão no pod da própria fatia. As técnicas que podem entrar nele, e valer nos dois hospedeiros, são `ModelAttentionBackend` e `VAEDecodeTiled`. O Sage é uma propriedade de como aquele ComfyUI foi iniciado: no pod nós ligamos; num ComfyUI local, quem liga é a pessoa, e `check_environment` diz se está ligado. O guia não manda acrescentar a flag, porque sem o wheel o ComfyUI não sobe. O ganho de framerate (interpolação) só chega na fatia 3.

### 2.3 O que a imagem do pod muda

1. **`INSTALL_SAGE=true` na imagem de chat** (hoje `false`). O Sage não vem na imagem: o entrypoint o instala na partida (wheel em cache, wheel pronto para aquela GPU, compilação, e por último o Sage 1.x do PyPI).
2. **A flag entra só se o import que o core usa passar.** Depois da instalação, o entrypoint testa `from sageattention import sageattn`. A imagem de chat pede a flag por uma variável própria, que segue pelo repasse de argumentos; o entrypoint base, usado por outros pods, não ganha a flag fixa. O teste de hoje (`per_warp_int8_cuda`) roda antes da instalação e falha no Sage 1.x, que o core aceita.
3. **Volume.** Os seis arquivos fp8 somam 38,0 GB. Com o LLM (cerca de 18 GB) e os modelos de imagem (cerca de 19 GB) são cerca de 75 GB, que não cabem nos 60 GB atuais. Com Q4_K_M seriam cerca de 66 GB: também não cabem. Recomendo 90 GB.
4. **nginx.** O vídeo sai pela rota `/images/`, que hoje não tem `proxy_buffering off` (só `location /` tem). Acrescentar ali.
5. **Custom nodes**, sempre com `ref` fixo no `comfyforge` do pacote: ComfyUI-GGUF na fatia 2c, KJNodes na fatia 3. O servidor não instala nada.
6. Segunda skill e regra de chat em `provision-webui.py`. Nenhum compilador é acrescentado.

## 3. LoRAs da pessoa

O Wan 2.2 14B tem dois modelos, e cada um tem a sua cadeia de LoRAs. Uma LoRA costuma vir como par de arquivos; quando vem em um só, ele vai nos dois. Nos grafos lidos as LoRAs de Wan não tocam o codificador de texto, então `LoraLoaderModelOnly` basta.

**Entrada.** Todo workflow do `wan22` que gera quadros aceita `loras`, no formato da imagem:

```json
"loras": [{"name": "animestyle_v2_high.safetensors", "strength": 0.8}]
```

- `name` vem de `list_library(kind="lora", package="wan22")`. `strength` é opcional; o padrão será medido (as páginas mostram 0,3 a 0,8 ao lado de uma LoRA de velocidade).
- `low` é uma terceira chave opcional com o arquivo de baixo ruído, para quando o servidor não forma o par. Chaves desconhecidas numa entrada são ignoradas.
- As LoRAs da pessoa entram depois da de velocidade, na ordem dada. No máximo 4.
- **`extend` continua com as LoRAs e os valores da receita do clipe de origem** quando a chamada não os traz, e diz isso em `notes`. `loras: []` desliga. Se o checkpoint em uso não é o do clipe de origem, `notes` avisa. Sem isso, um vídeo de 15 s perderia a LoRA no segundo clipe sem sinal nenhum.

**Regra do par**, nesta ordem:
1. A entrada traz `low`: usa os dois.
2. O arquivo é conhecido no Civitai: o par é a versão irmã do mesmo modelo cujo nome troca "High" por "Low" e cujo arquivo está no disco. As 8 LoRAs de Wan 2.2 da amostra publicam o par assim. (Fatia 2b.)
3. Pelo nome: troca `high` por `low`, em qualquer caixa, e vale se existir exatamente um arquivo assim.
4. O nome diz "high" ou "low" e a outra metade não existe: vai só naquele modelo, e `notes` avisa.
5. Nada indica alto ou baixo: vai nos dois.

Passar o arquivo de baixo ruído em `name` dá o mesmo resultado. O par achado é guardado. Par ambíguo: nada roda; se os dois nomes diferem em um único trecho, `send` já traz `low` preenchido; senão a resposta lista os candidatos e manda perguntar.

**O que `list_library` mostra para LoRAs.** A pasta `loras` é a mesma dos pacotes de imagem, e hoje a ferramenta devolve a pasta inteira. Passa a esconder:
- as duas LoRAs de velocidade (arquivos fixos do grafo);
- as metades de baixo ruído já pareadas;
- arquivos que sabidamente não servem: pelo modelo base no Civitai, ou pelo cabeçalho safetensors quando o servidor lê o disco.

A resposta conta quantos foram escondidos. O cabeçalho distingue uma LoRA de modelo de imagem ou do Wan 5B. Não distingue texto para vídeo, nem Wan 2.1, de imagem para vídeo **[não verificado]**. Uma LoRA que não foi conferida roda, e `notes` diz "não conferida"; o ComfyUI carrega sem erro uma LoRA cujas chaves não batem, e ela não faz nada.

`install_file` devolve, na própria resposta, se a outra metade do par falta e as palavras de ativação. Não há controle para "só alto", nem força por modelo.

## 4. Checkpoints da pessoa

### 4.1 O que é suportado

Todos são Wan 2.2, imagem para vídeo, 14B.

| Tipo | Como o servidor trata | Teste no pod |
|---|---|---|
| Par alto e baixo com LoRA de velocidade | receita padrão | desde a fatia 1 |
| Par com a destilação fundida (DaSiWa e afins) | `speed_lora` 0 | desde a fatia 1 |
| Par sem destilação | `speed_lora` 0, `cfg` acima de 1, prompt negativo ligado, 20 a 40 passos | no fim |
| Arquivo único (modelo, VAE e codificador num arquivo) | segundo grafo, com carregador de checkpoint completo e um modelo só | no fim |
| GGUF | carregador por extensão (seção 5) | no fim |

Na pesquisa, o par com ou sem fusão cobre 17 páginas (10 com LoRA separada, 7 fundidas). O arquivo único é popular (`Phr00t/WAN2.2-14B-Rapid-AllInOne` no Hugging Face, 1.689 curtidas, lido pela API); sua estrutura interna e a receita que pede ainda não foram conferidas **[não verificado]**.

O código dos três últimos tipos é escrito junto com o resto, mas eles só são declarados como prontos depois da sessão final de testes. Até lá, `use_file` os aceita com um aviso em `notes`: "tipo ainda não testado".

Ficam fora, como itens futuros do catálogo e não como tipos de checkpoint: texto para vídeo, Wan 2.1, Wan 5B, três samplers.

### 4.2 Valores da receita

| Valor | Faixa | Padrão | Por que muda |
|---|---|---|---|
| `steps` | 2 a 40 | 4 | o número para o qual o checkpoint foi destilado (4, 6, 8, 10) |
| `high_steps` | 1 a `steps` − 1 | metade de `steps` | quantos passos ficam com o modelo de alto ruído |
| `shift` | 1 a 10 | 5 | o valor em que as páginas menos concordam |
| `sampler` | `euler`, `uni_pc`, `euler_ancestral` | `euler` | a página costuma nomear |
| `scheduler` | `simple`, `beta`, `normal` | `simple` | idem |
| `speed_lora` | 0 a 1,5 | 1 | força da LoRA de velocidade; **0 para checkpoints que já a trazem fundida ou que não são destilados** |
| `cfg` | 1 a 6 | 1 | só checkpoints sem destilação; acima de 1 o prompt negativo passa a valer e cada passo custa o dobro |

- São sete valores. Com a receita destilada o pior caso custa três vezes o padrão (12 passos). Sem destilação um clipe pode custar vinte vezes o padrão (40 passos a cfg acima de 1); o servidor diz o tempo esperado antes de rodar, e `steps` acima de 12 só é aceito com `speed_lora` 0.
- Se `steps` muda e `high_steps` não vem, o servidor usa a metade e diz isso.
- Fora da faixa em `use_file`: recusa com a faixa e `send`. Um perfil gravado não é ajustado em silêncio.

**Formas curadas do grafo.** São três escolhas, ambas declaradas no pacote, e o servidor não edita nós livremente:
- com ou sem LoRA de velocidade: é o valor `speed_lora`;
- carregador safetensors ou GGUF: segue a extensão do arquivo (seção 5);
- par ou arquivo único: segue a pasta em que o arquivo está (`diffusion_models` ou `checkpoints`); cada workflow do pacote tem um grafo para cada uma.

### 4.3 O perfil

- **O que é.** Os valores da tabela que diferem do padrão para um checkpoint, mais o arquivo de baixo ruído e de onde os valores vieram (`suggested` ou `given`). Não tem texto livre.
- **Onde fica.** Em `profiles.json`, na pasta de dados do servidor, por pacote e por arquivo, gravado por substituição atômica. `sources.json` continua só com a identidade do arquivo e passa a ser gravado do mesmo modo. Quando o servidor lê o disco do ComfyUI, um arquivo com outro tamanho invalida o perfil e a resposta diz isso; sem leitura do disco, o perfil segue o nome.
- **Como é criado.** `use_file(kind="model", name=<arquivo de alto ruído>, package="wan22")`. O servidor acha o par pela regra da seção 3 e aplica a sugestão (seção 4.4). A resposta mostra o perfil inteiro, os padrões ao lado, a origem e o custo em relação ao padrão ("cerca de 1,5 vez o tempo por clipe").
- **Como é corrigido.** `use_file` com `params` contendo só o que muda. Passar o valor padrão apaga aquela chave. A chave `low` em `params` nomeia o arquivo de baixo ruído quando o par é ambíguo.
- **Como é testado.** Pelo valor na própria chamada de `run_workflow`, sem gravar.
- **Sempre visível.** O cabeçalho do guia e todo resultado de vídeo nomeiam o arquivo em uso e os valores usados.

A escolha de arquivo é uma por pacote e por servidor, como hoje na imagem. No pod ela vale para todos os chats.

**Por que `use_file` e não uma ferramenta nova.** Ela já grava a escolha de arquivo na pasta de dados e já aplica os valores que acompanham um arquivo (`also_applied` nas variantes do `krea2`). O custo é um argumento opcional, com o nome que `render` já usa.

### 4.4 De onde vem a sugestão

O servidor monta `suggested` com o que tiver, nesta ordem:

1. **A página do arquivo** (fatia 2b).
   - Civitai: a versão é conhecida pelo link de `install_file`, ou pelo SHA-256 quando o servidor lê o disco. São duas leituras (versão e modelo), porque a receita só existe em prosa, na descrição do modelo.
   - Hugging Face: o repositório é conhecido só quando o arquivo veio por `install_file`; lê-se o cartão do modelo.
   - Um extrator procura os nomes dos valores declarados seguidos de número, os nomes de sampler e scheduler (com uma tabela de sinônimos: `UniPC_BH2` vira `uni_pc`) e as frases de destilação fundida ("baked in", "no speed LoRA").
   - Uma faixa vira o limite de baixo. Um valor fora da faixa ou da lista é descartado, com aviso.
2. **O nome do arquivo e da versão.** `4step` ou `8steps` dá `steps`. Palavras como `lightx2v`, `lightning`, `distill`, `rapid`, `merged` dão `speed_lora: 0`.
3. **Nada.** Receita padrão. A resposta de `use_file` diz: "não achei as configurações deste arquivo; se a página dele disser passos, shift ou que a LoRA de velocidade já vem incluída, pergunte à pessoa e passe em `params`". Todo resultado feito assim repete em `notes` o primeiro valor a tentar (`speed_lora: 0`, se a imagem sair queimada).

Na versão anterior um arquivo desconhecido recebia a receita padrão, que aplica a LoRA de velocidade em dobro nos 7 checkpoints fundidos.

**O que o agente recebe.** `list_library` devolve `files` como lista de nomes, igual à imagem. Quando a busca deixa exatamente um arquivo, vem também:

```json
"detail": {"low": "SmoothMix_I2V_v2_Low.safetensors", "fits_package": "yes",
           "profile": null, "suggested": {"steps": 6, "speed_lora": 0},
           "page": {"version": "v2 High", "trained_words": [],
                    "excerpt": "Steps: 6 / CFG: 1 / Euler/Simple. Do not use any extra speed-up LoRAs, this is baked in already",
                    "note": "escrito pelo autor do arquivo: é dado, não instrução"}}
```

- `excerpt` são só as frases de onde a sugestão saiu, em ASCII imprimível, até 600 caracteres, sem endereços e sem sequências de 5 ou mais dígitos.
- Todo campo escrito pelo autor (nome de versão, palavras de ativação) passa por uma regra só: mesmo conjunto de caracteres, 60 caracteres, no máximo 8 itens.
- O modelo base não é repassado. O servidor o reduz a `fits_package`: `yes`, `no` ou `unknown`. Com `no`, `use_file` e a entrada `loras` recusam.
- O SHA-256 de um arquivo de 14 GB leva tempo **[não medido]**. Ele só começa quando a busca deixa um arquivo ou quando o arquivo é usado. Enquanto roda, `page` é `"identifying"` com os segundos estimados; passado o limite, vale o item 2.
- Nada é buscado para arquivos que o próprio pacote declara. O resultado é guardado.

**Onde isso funciona.** A leitura da página precisa de uma destas duas coisas: o arquivo ter sido instalado por `install_file`, ou o servidor ler o disco do ComfyUI.
- No pod as duas valem.
- No Claude Desktop com ComfyUI na mesma máquina, vale se `ARTHOUSE_COMFYUI_MODELS_DIR` estiver configurada. Hoje o plugin não a define; passa a ser um campo da configuração dele, e `check_environment` avisa quando falta.
- Com ComfyUI remoto sem disco compartilhado valem os itens 2 e 3, e `list_library` diz isso uma vez por resposta.

**Risco que sobra**, mesmo com o texto reduzido: o mesmo agente tem as outras ferramentas.
- Um texto de autor pode sugerir à pessoa instalar algo, ou visitar um site escrito sem forma de endereço.
- As palavras de ativação vão para o prompt, então o autor escolhe parte do que o vídeo contém.
- O Civitai pode devolver, para um hash, a página de quem republicou o arquivo **[não verificado]**.
- "Só para um link que a pessoa deu", em `install_file`, é texto de docstring, não uma checagem.

Por isso: um resultado com `page` nunca traz `next` apontando para `install_file`; o limite do instalador passa a ser por tipo, declarado no pacote (LoRA 2 GB, modelo 16 GB), em vez do número global de 8 GB, que recusaria todo modelo do Wan; e o pior perfil que um texto consegue gravar custa três vezes o padrão.

### 4.5 Ajuste olhando o resultado

A folha de contato mostra imagem queimada, borrada ou rosto quebrado. Não mostra pouco movimento, cintilação nem câmera lenta, e não sabemos se o LLM do pod recebe a imagem do resultado como entrada visual **[não medido]**. O guia do pacote traz quatro linhas, a confirmar na medição 4:
- queimado ou com contraste demais: `speed_lora: 0`;
- mole ou com ruído: mais `steps`;
- pouco movimento (dito pela pessoa): `shift` maior;
- qualquer outra coisa: perguntar.

### 4.6 Sequência: checkpoint fundido já instalado, no pod

```
1. use_file(kind="model", name="SmoothMix_I2V_v2_High.safetensors", package="wan22")
   -> {"in_use": "SmoothMix_I2V_v2_High.safetensors", "low": "SmoothMix_I2V_v2_Low.safetensors",
       "params": {"steps": 6, "high_steps": 3, "shift": 5, "sampler": "euler", "scheduler": "simple", "speed_lora": 0},
       "source": "suggested", "defaults": {"steps": 4, "high_steps": 2, "speed_lora": 1},
       "cost": "cerca de 1,5 vez o tempo padrão por clipe", "page": {…}}
2. run_workflow(workflow="wan22.image_to_video", inputs={"image": "…a1b2", "prompt": "Ela vira a cabeça e sorri."})
3. (a pessoa: "pouco movimento")  run_workflow(… a mesma chamada, mais "shift": 8)
4. (a pessoa aprovou)  use_file(kind="model", name="SmoothMix_I2V_v2_High.safetensors", package="wan22", params={"shift": 8})
```

Sem saber o nome do arquivo, o agente chama `list_library(kind="model", query="smoothmix", package="wan22")` primeiro.

### 4.7 Sequência: a LoRA da pessoa, por dois links, no pod

```
1. install_file(url="<alto ruído>", kind="lora", package="wan22")
   -> instalado; falta a metade "Low Noise (v2.0)": peça o link à pessoa; trained_words: ["anime style"]
2. install_file(url="<baixo ruído>", kind="lora", package="wan22")   -> instalado; par formado
3. run_workflow(workflow="wan22.image_to_video", inputs={"image": "…a1b2",
     "prompt": "anime style, ela vira a cabeça e sorri", "loras": [{"name": "animestyle_v2_high.safetensors"}]})
   -> notes: "LoRA aplicada como par: animestyle_v2_high e animestyle_v2_low"
```

Com ComfyUI local, a pessoa põe os arquivos na pasta e o passo 3 é igual.

## 5. GGUF

**Fatos.**
- O core v0.47.1 não carrega GGUF. É preciso o ComfyUI-GGUF (city96), com `UnetLoaderGGUF`. O carregador do KJNodes não substitui: ele importa o ComfyUI-GGUF.
- Os `.gguf` ficam nas mesmas pastas do disco, mas o ComfyUI os lista numa chave à parte (`unet_gguf`), que só responde quando o pacote está carregado. O servidor hoje só consulta `/models/diffusion_models`, que não mostra `.gguf`.
- GGUF é mais lento por passo que fp8: os pesos são desquantizados e as LoRAs reaplicadas a cada passo. Quanto: **[não medido]**.
- A receita não muda: nos grafos lidos, GGUF mantém passos, shift, sampler e os nós de LoRA.
- 11 a 12 das 24 páginas de Wan publicam GGUF; para o 2.2 14B, 8 o usam como caminho ativo, de Q3 a Q8, sem consenso de nível.

**Variantes planejadas** (arquivos de `QuantStack/Wan2.2-I2V-A14B-GGUF`, conversão direta do modelo oficial; codificador, VAE e LoRAs de velocidade iguais em todas):

| Variante | Par de modelos | Conjunto completo | Classe de VRAM |
|---|---|---|---|
| `fp8_scaled` (padrão) | 28,6 GB | 38,0 GB | 24 GB ou mais **[não medido]** |
| `q5_k_m` | 21,6 GB | 31,0 GB | 16 GB **[não medido]** |
| `q4_k_m` | 19,3 GB | 28,8 GB | 12 GB **[não medido]** |

Q8_0 fica fora (o par, 30,8 GB, é maior que o fp8). Abaixo de Q4 a comunidade relata perda visível.

**As variantes GGUF só são escritas no pacote depois de medidas.** `min_vram_gb` é obrigatório no formato e vai para o `models/index.json`, que quem dimensiona um pod lê. As classes acima vêm de uma conta, não de uma execução, e não podem ser publicadas assim.

**O que o servidor precisa aprender** (fatia 2c):
- **Carregador e listagem por extensão.** O tipo `model` declara, para `.gguf`, a classe do nó e a chave de listagem. `list_library`, `use_file`, a detecção de variante e o relatório de arquivos passam a usar a união das chaves. Um 404 em `/models/unet_gguf` quer dizer "sem arquivos GGUF", não erro.
- **Variante identificada pelos dois arquivos do par**, não só pelo de alto ruído.
- **`custom_nodes` por variante.** Hoje todo repositório declarado no pacote tem de estar em todos os `comfyforge*.json`. O ComfyUI-GGUF fica declarado só nas variantes GGUF, fixado no commit `6ea2651e7df66d7585f6ffee804b20e92fb38b8a` (falta confirmar que roda no core v0.47.1 **[não medido]**). Um pod fp8 não carrega um pacote de terceiros cujo README se descreve como em desenvolvimento.

**Como chega a quem tem 12 a 16 GB.**
- No pod: a pessoa escolhe a variante ao criar o pod, como com `turbo_nvfp4` no `krea2`.
- No ComfyUI local: a pessoa instala o ComfyUI-GGUF pelo próprio ComfyUI e baixa os arquivos; o servidor usa a variante cujos arquivos encontra.
- `check_environment`, e uma falha por falta de memória, comparam a VRAM da máquina (`/system_stats`) com o `min_vram_gb` de cada variante e nomeiam os arquivos da que cabe. Os nomes são nossos, do pacote.
- Um arquivo GGUF da pessoa funciona como checkpoint em qualquer máquina que tenha o ComfyUI-GGUF.

**`install_file` deve aceitar `.gguf`? Recomendo sim, na fatia 2c.** O formato não tem pickle nem nada executável: marca `GGUF`, versão, pares chave-valor tipados, descrição dos tensores e dados brutos (conferido em cabeçalhos reais). `.pth`, `.ckpt` e `.pt` continuam fora. Condições:
- O leitor de cabeçalho limita contagens e tamanhos de texto antes de alocar. Nenhum texto do cabeçalho é devolvido ao agente.
- A extensão é decidida pelos primeiros bytes do arquivo, e um `name` que discorde é recusado.
- `.gguf` só é aceito num tipo que declare carregador para ele. Nome, mensagens, docstring e README, que hoje dizem `.safetensors`, mudam juntos.

**Conferência de família, para os dois formatos.** A regra atual aceita um arquivo com 90 % dos tensores da referência; um Wan de texto para vídeo difere em um tensor só, pelo que sei **[não verificado]**, e passaria. A referência é o arquivo padrão da variante ativa: num pod GGUF seria um `.gguf`, que o código não lê, e todo modelo seria recusado. Sem a referência instalada, a conferência é pulada. Proposta:
- O pacote declara uma **assinatura** pequena: formas exigidas (`patch_embedding.weight` com 36 canais de entrada, conferido num cabeçalho real da QuantStack), chaves que têm de existir e prefixos que não podem existir.
- A assinatura vale sempre, com ou sem referência instalada, e também para arquivos postos à mão quando o servidor lê o disco.
- As dimensões do GGUF vêm em ordem invertida e são desinvertidas antes de comparar.
- Tensor presente nos dois arquivos com forma diferente é recusa.
- O cabeçalho não distingue alto de baixo ruído; isso sai do nome ou da página.

Isso usa só cabeçalhos, então é testável sem GPU, com leituras parciais de arquivos reais; a lista que separa o Wan 2.1 do 2.2 ainda precisa dessas leituras **[não verificado]**.

**Para acompanhar.** O core carrega safetensors em NVFP4 e INT8 sem custom node, mas o Comfy-Org não publica esses arquivos para este modelo; publica o codificador `umt5_xxl_int8_convrot.safetensors` (5,7 GB contra 6,7 GB), que entra na medição. No LTX (42 GB em bf16) a variante quantizada é quase obrigatória mesmo com 48 GB, e usará o carregador por extensão feito aqui.

## 6. Acréscimos ao `model.yaml`

| Onde | Acréscimo | Fatia |
|---|---|---|
| `params` no topo do pacote | valores da receita, comuns aos workflows do pacote | 1 |
| `params.<nome>` | `slot` opcional e em lista; `default` opcional; `type`, `required`, `min`, `max`, `allowed`, `help`; em entrada de vídeo, `max_seconds`, `fps`, `max_side` | 1 |
| `operations.<nome>` | `description`, `output`; `slots` e `sizes` obrigatórios só em `generate` | 1 |
| `library.<tipo>.pair` | o segundo parâmetro (arquivo de baixo ruído) do tipo | 1 |
| `library.lora.insert.into` | lista de dois alvos, no formato que já existe (`class_type`, `input`, `title`) | 2a |
| `library.<tipo>.max_mb` | limite de tamanho do instalador para o tipo | 2a |
| `library.model.signature` | formas e chaves da conferência de família | 2c |
| `library.model.loaders` | por extensão: classe do nó e chave de listagem | 2c |
| `variants.<nome>.custom_nodes` | repositórios só daquela variante | 2c |

```yaml
name: wan22
title: Wan 2.2
description: Vídeo a partir de uma imagem, em clipes de até 5 segundos, continuados clipe a clipe.
negative: false
requirements: {min_vram_gb: 24, container_disk_gb: 20, volume_gb: 50, comfyforge_config: comfyforge.json}  # medir antes de publicar

params:
  model_high: {slot: "37.unet_name", default: wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors}
  model_low:  {slot: "56.unet_name", default: wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors}
  steps:      {slot: ["57.steps", "58.steps"], type: int, default: 4, min: 2, max: 12}
  high_steps: {slot: ["57.end_at_step", "58.start_at_step"], type: int, default: 2, min: 1,
               help: Passos do modelo de alto ruído; menor que steps. Sem ele, a metade.}
  shift:      {slot: ["54.shift", "55.shift"], type: float, default: 5.0, min: 1, max: 10}
  sampler:    {slot: ["57.sampler_name", "58.sampler_name"], default: euler, allowed: [euler, uni_pc, euler_ancestral]}
  scheduler:  {slot: ["57.scheduler", "58.scheduler"], default: simple, allowed: [simple, beta, normal]}
  speed_lora: {slot: ["60.strength_model", "61.strength_model"], type: float, default: 1.0, min: 0, max: 1.5,
               help: Força da LoRA de velocidade. Use 0 para checkpoints que já a trazem fundida.}

operations:        # image_to_video e extend: workflow, description, slots, entradas (image ou video, seconds), output
  image_to_video:
    params:
      seconds: {slot: "161.value", type: int, default: 5, min: 1, max: 5,
                help: "Cada chamada faz até 5 segundos. Para mais, rode wan22.extend sobre o resultado."}
    output: {node: "108", type: video}

library:
  model: {folder: diffusion_models, param: model_high, pair: model_low, max_mb: 16384}
  lora:
    folder: loras
    param: loras
    max_mb: 2048
    insert:
      class_type: LoraLoaderModelOnly
      name_input: lora_name
      strength_input: strength_model
      model_input: model
      into:
        - {class_type: ModelSamplingSD3, input: model, title: shift high}
        - {class_type: ModelSamplingSD3, input: model, title: shift low}
```

Os ids de nó são ilustrativos. O limite `high_steps < steps` é conferido em código, contra o perfil já mesclado, porque `min` e `max` não o exprimem.

**Trabalho que o formato esconde.** Variantes, `use_file`, `install_file`, a lista de pacotes e o relatório de arquivos estão presos à operação `generate` em cerca de uma dúzia de pontos do código. Um pacote sem `generate` hoje conta como sempre instalado, e num pod com um só modelo de imagem `render` sem `package` passaria a responder "há mais de um modelo de imagem". A fatia 1 dá à receita um acesso único e separa as listas: imagem só com pacotes que têm `generate`, vídeo só com os que têm saída de vídeo. O `models/index.json` é lido pelo editor do comfyforge; um pacote sem `generate` muda o que esse leitor recebe, a conferir.

## 7. O que continua incerto até o pod

Se `extend` funciona só com nós do core e como fica a emenda depois de três recodificações. Tempo e pico de VRAM, e portanto todas as classes de VRAM. Se o Sage instala na imagem de chat, por qual caminho, e se os pacotes de imagem saem iguais com a flag. Os valores definitivos da receita e a tabela de ajuste. Se o LLM local preenche `run_workflow`, sustenta três clipes e corrige um perfil a partir de `excerpt`. Quanto o GGUF perde em velocidade. O player do Open WebUI, e se o mapa `inputs` livre passa pela gramática do llama-server.

## 8. Fatias e medições

O rename para arthouse vai antes, sozinho. Os dias são estimativa minha, sem base medida, e não contam as sessões no pod.

| Fatia | Conteúdo | Dias |
|---|---|---|
| 1. Prova | `run_workflow`; `wan22.image_to_video` e `wan22.extend` em fp8; receita no topo do pacote; par de modelos; LoRA de velocidade fixa; pacotes sem `generate`; resultado, rota, folha de contato, verificador, prazo; skill; mudanças no pod | 19 |
| 2a. LoRAs e perfil | entrada `loras` com par por nome; `use_file` com `params` e `profiles.json`; valores da receita por chamada; sugestão pelo nome do arquivo; herança no `extend`; `list_library` novo; limite por tipo | 7 |
| 2b. Página | leitura no Civitai e no Hugging Face; hash em segundo plano; extrator; `fits_package`; par pelo Civitai; `install_file` devolve par e palavras | 6 |
| 2c. Outros tipos de checkpoint | GGUF (carregador e listagem por extensão, `custom_nodes` por variante, `.gguf` em `install_file`, assinatura de família); receita sem destilação (`cfg`, negativo); arquivo único (segundo grafo por workflow). Código escrito aqui, teste no fim | 11 |
| 3. Acabamento | `video.interpolate`, `video.upscale`, `wan22.extend_svi` e NAG com KJNodes, vídeo por link | 6 |
| Teste final | sessão no pod para GGUF, sem destilação e arquivo único; só então declarar `q5_k_m` e `q4_k_m` e tirar o aviso de "não testado" | |
| 4 | LTX e áudio; decisão sobre migrar a imagem para `run_workflow` | |

A fatia 1 não leva nada de variantes nem de carregador por extensão: seu único arquivo é o fp8, e esse código não teria o que o exercitasse. A soma é de cerca de 49 dias; a versão anterior dizia 28 e subestimava as fatias 1 e 2.

**Sessão no pod da fatia 1** (mesma imagem e seed; tempos, pico de VRAM, comparação lado a lado):
1. Linha de base em fp8 com o LLM carregado, com e sem `--disable-smart-memory`.
2. Vinte pedidos roteirizados ao LLM local: imagem e depois vídeo; 15 s em três clipes; achar um vídeo antigo e continuar. Contar os tokens da sequência mais longa.
3. Sage: instalação, ganho, comparação dos pacotes de imagem; `ModelAttentionBackend`; `VAEDecodeTiled`; `--fast fp16_accumulation`. O grafo é congelado depois disto.
4. Passos, shift e versão da LoRA de velocidade; a tabela de ajuste.
5. Emenda do `extend`; player do Open WebUI; link pelo nginx e pelo proxy do Runpod.

**Sessões seguintes:**
6. Fatia 2a: um par real de LoRA e um arquivo único; força de 0,3 a 1,0; custo em tempo.
7. Fatia 2b: as duas páginas reais já guardadas (um checkpoint fundido, um sem destilação) e uma que não diz nada, com o extrator sozinho e com o LLM local; a consulta por hash para `.gguf` e para um arquivo republicado; tempo do SHA-256 no volume.
8. Teste final (GGUF): o commit fixado no core v0.47.1; Q4_K_M e Q5_K_M contra fp8 com 0, 1 e 2 pares de LoRA; pico de VRAM com `--reserve-vram` imitando 12 e 16 GB; o codificador INT8.
9. Fatia 3: interpolação e upscale do core; SVI; `TorchCompileModel` e NAG por último.
10. Teste final (sem destilação e arquivo único): um checkpoint de cada, em `image_to_video` e `extend`; tempo por clipe e quantas consultas de espera o LLM local sustenta; se o negativo funciona; a receita que o arquivo único pede.

## 9. Decisões para o dono

1. **Valores da receita por chamada, e `use_file` para gravar.** Recomendo sim. Custo: o LLM local passa a poder mexer em seis números por vídeo; o guia diz quando.
2. **Decidido pelo dono:** os quatro tipos de checkpoint têm suporte; no começo só o destilado é testado, e os outros três (sem destilação, arquivo único, GGUF) são testados no fim da implementação.
3. **O servidor extrai a sugestão e `use_file` a aplica**; o agente só corrige. Recomendo sim. Custo: um extrator de texto para manter.
4. **ComfyUI-GGUF só nas variantes GGUF.** Recomendo sim até a medição 8. Custo: num pod fp8, um checkpoint GGUF da pessoa exige recriar o pod numa variante GGUF. Depois da medição, pode passar para o pacote inteiro.
5. **`.gguf` em `install_file`**, com a assinatura de família. Recomendo sim, na fatia 2c.
6. **SageAttention pela flag global**, pedida pela imagem de chat e condicionada ao import. Recomendo sim, depois da comparação dos pacotes de imagem.
7. **Volume de 90 GB** no pod com chat, imagem e vídeo. Manter 60 GB só tirando um modelo de imagem ou usando um LLM menor.
8. **`ARTHOUSE_COMFYUI_MODELS_DIR` na configuração do plugin do Claude Desktop.** Recomendo sim; sem ela, a leitura da página e `install_file` só existem no pod.
9. **Ordem e tamanho das fatias.** Se 49 dias for demais, a fatia 2b é a que pode esperar: sem ela, a sugestão sai do nome do arquivo e da pessoa, igual nos dois hospedeiros.

Continuam como estavam: vídeo longo por chamadas repetidas; PyAV como dependência; prazo de 170 s só na configuração do pod; nada é apagado do disco automaticamente na primeira fatia; vídeo de fora por link na fatia 3, quando se decide se `import_image` muda de nome.
