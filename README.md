# LiveEdit com seleção por SAM 2

Carregue um vídeo, clique na pessoa, na roupa ou no objeto e confira a seleção em verde. O SAM 2.1 acompanha essa seleção nos quadros seguintes. Você pode desfocá-la na CPU ou pedir ao LiveEdit uma alteração por texto, como mudar a cor de uma roupa, em uma GPU NVIDIA.

Este editor trabalha com arquivos de vídeo. Na edição por texto, o LiveEdit recebe o clipe e a instrução. O compositor usa as máscaras temporais do SAM para copiar a área editada sobre os quadros originais. Uma instrução que aumente a silhueta do objeto fica limitada à seleção. A qualidade do recorte depende dos pontos escolhidos, do movimento e das oclusões.

## Rodar localmente

No Linux, use Python 3.10, 3.11 ou 3.12 com suporte a `venv` e FFmpeg 6 ou superior com `ffprobe`, `libx264` e `libx264rgb`. Na raiz do repositório, execute:

```bash
bash scripts/setup-editor.sh
.venv-editor/bin/python -m editor.web --port 3000
```

Abra a porta 3000 no navegador do computador onde o editor está rodando. Carregue um vídeo, marque um ou mais pontos em **Incluir** e use **Excluir** para separar o fundo. Gere a máscara e escolha a edição. A prévia verde mostra o primeiro quadro. Mudar os pontos ou o arquivo exige gerar uma nova máscara.

O instalador prepara os ambientes Python do editor e do SAM, verifica os hashes dos pesos e deixa o modelo em `.runtime/sam2.1-hiera-tiny/`. Depois da instalação, o SAM pode trabalhar offline. Para usar pesos já convertidos, defina `SAM2_MODEL` com o caminho absoluto de um diretório compatível com `Sam2VideoModel` e `Sam2VideoProcessor`. No Linux, o instalador padrão utiliza PyTorch para CPU.

## Editar por texto em um servidor NVIDIA

O instalador de inferência requer Linux x86_64, uma GPU NVIDIA Ampere ou posterior com BF16, driver compatível, compilador C++, Python 3.10 com headers e o CUDA Toolkit de desenvolvimento 11.8, 12.6 ou 12.8. Ele prepara um ambiente separado com PyTorch 2.7.1, compila FlashAttention 2, testa um kernel na GPU e baixa os pesos oficiais do Wan 2.1 e do LiveEdit. A primeira instalação requer acesso ao Hugging Face. As revisões e os hashes dos pesos ficam registrados em `.runtime/liveedit/revisions.json`.

```bash
bash scripts/setup-editor.sh
bash scripts/setup-liveedit-gpu.sh --check
bash scripts/setup-liveedit-gpu.sh
.venv-editor/bin/python -m editor doctor
.venv-editor/bin/python -m editor.web --host 0.0.0.0 --port 3000
```

Em uma nuvem com encaminhamento privado, encaminhe a porta 3000 para acessar a interface. **Editar com LiveEdit** usa a GPU para gerar o vídeo. O SAM continua disponível na CPU. A configuração de inicialização do Codex Cloud usa a mesma porta.

## Usar uma GPU da Modal

O cliente roda nesta máquina e envia o vídeo selecionado, as máscaras e a instrução para uma função com uma H100 na sua conta Modal. A primeira execução constrói a imagem CUDA e baixa os pesos na infraestrutura da Modal. A compilação com H100 e as inferências podem gerar cobrança. A imagem pode ser reutilizada nos trabalhos seguintes.

Na sua máquina, a partir do checkout Git, instale o cliente e configure o perfil. O comando de autenticação abaixo solicita o novo token interativamente:

```bash
python3 -m venv .venv-modal
.venv-modal/bin/python -m pip install -r requirements-modal.txt
.venv-modal/bin/modal token set --profile kacerato
.venv-modal/bin/modal token info --profile kacerato
```

No Codex Cloud, use os campos seguros `MODAL_TOKEN_ID` e `MODAL_TOKEN_SECRET` se preferir fornecer as credenciais ao processo. A conexão precisa alcançar a API da Modal para autenticar e iniciar a GPU. Com credenciais de ambiente, o argumento de perfil é opcional.

Para usar a interface com esse backend, inicie `MODAL_PROFILE=kacerato .venv-editor/bin/python -m editor.web --port 3000 --backend modal`. Para rodar um único clipe diretamente:

```bash
.venv-modal/bin/modal run --profile kacerato scripts/modal_edit.py::main \
  --video vendor/LiveEdit/test_cases/test.mp4 --box '512,0,1068,393' \
  --instruction "Turn the large strawberry blue." --output outputs/morango-modal.mp4
```

Você também pode passar `--masks outputs/morango` no lugar de `--box` para reutilizar uma seleção feita pelo SAM. O lote aceita até 480 quadros e 192 MiB de entrada somando vídeo e máscaras. Escolha um novo nome de saída para cada execução.

## Usar pela linha de comando

As coordenadas são pixels do primeiro quadro, na orientação exibida. O ponto positivo usa o rótulo `1` e o negativo usa `0`. Também é possível usar uma caixa. Este exemplo seleciona o morango atrás das groselhas no clipe incluído pelo projeto original:

```bash
VIDEO=vendor/LiveEdit/test_cases/test.mp4
PY=.venv-editor/bin/python
"$PY" -m editor mask "$VIDEO" outputs/morango --box 512 0 1068 393 \
  --point 810 145 1 --point 710 182 1 --point 750 353 0 --point 910 328 0
"$PY" -m editor blur "$VIDEO" outputs/morango outputs/desfoque.mp4
"$PY" -m editor edit "$VIDEO" outputs/morango outputs/morango-azul.mp4 \
  --instruction "Turn the large strawberry blue."
```

Cada seleção fica em seu próprio diretório, com um PNG por quadro e um manifesto associado ao arquivo de origem. Para compor um vídeo candidato já editado, use `python -m editor compose ORIGINAL CANDIDATO PASTA_DE_MASCARAS SAIDA.mp4` no ambiente do editor. Fonte e candidato devem ter dimensões, taxa de quadros constante e contagem iguais.

O MP4 de composição usa H.264 RGB sem perdas para preservar os pixels decodificados fora da máscara e copia as faixas de áudio compatíveis da fonte. Para um aparelho que exija H.264 em YUV 4:2:0, gere uma cópia de reprodução com `ffmpeg -i saida.mp4 -c:v libx264 -pix_fmt yuv420p -c:a aac reproducao.mp4`. Se o vídeo tiver taxa variável, normalize-o antes de marcar a seleção, por exemplo com `ffmpeg -i celular.mov -vf fps=30 -c:v libx264 -c:a aac entrada.mp4`.

## Verificação e fontes

Rode `.venv-editor/bin/python -m unittest discover -s tests -v` para testar o compositor, a associação das máscaras à fonte, o adaptador de inferência e os estados da interface. Os testes de alinhamento do adaptador usam uma saída controlada. Para verificar a geração neural, é preciso executar uma edição por texto e inspecionar o MP4 em uma máquina com GPU e pesos instalados.

O código original está em `vendor/LiveEdit/`, na revisão `77a9fcc6ee2e2d84d232877e4494f9e8c563514a`, com a licença Apache 2.0 do projeto. Os pesos são baixados pelo instalador. [Código do LiveEdit](https://github.com/cp-cp/LiveEdit) · [Checkpoint LiveEdit](https://huggingface.co/cp-cp/LiveEdit) · [Base Wan 2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) · [Segment Anything 2](https://github.com/facebookresearch/sam2)
