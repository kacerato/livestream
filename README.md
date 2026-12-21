# Trama · Estúdio de movimento

Na saída do estúdio, a pessoa da foto de referência aparece no lugar de quem está na webcam ou no vídeo. O cenário vem da própria gravação, e o rosto, o corpo e a roupa vêm da referência. A aplicação roda em português no navegador. A foto, o vídeo e os quadros da câmera ficam no dispositivo. O servidor entrega os arquivos do site, o WebAssembly e o modelo de pose.

## Experimentar

1. Abra o estúdio. Uma ilustração animada permite experimentar o controle **Movimento do tecido** e visualizar o esqueleto sem usar a câmera.
2. Carregue uma foto frontal de uma pessoa, da cabeça aos pés, com braços afastados e fundo contrastante. O estúdio detecta a pose e recorta a silhueta.
3. Selecione a câmera e permita o acesso ou escolha um vídeo com uma pessoa em movimento. Mantenha a câmera parada e enquadre uma pessoa por vez, incluindo os pés. Confira no monitor que a referência aparece no seu lugar e que o cenário continua visível. Levante um braço e ajuste o tecido para observar a mudança na manga e na lateral do tronco. Depois, aproxime o punho da lateral da roupa e desloque-o para observar a tração local.
4. Use tela cheia para ampliar a saída. Para transmitir, capture a janela do navegador no OBS e configure o destino da live no próprio OBS. Para uma videochamada, ative **Iniciar câmera virtual** no OBS e selecione **OBS Virtual Camera** como câmera na chamada. O navegador usa a webcam física como entrada.

## Rodar localmente

Requer Node.js 22.12 ou superior (Node 24 recomendado), npm e um navegador moderno com WebGL 2. O primeiro comando de instalação busca as dependências e os pesos em registry.npmjs.org. Depois da instalação, a inferência funciona sem serviços externos, chave de API ou GPU de servidor.

```sh
git clone https://github.com/kacerato/livestream.git
cd livestream
npm ci
npm run dev
```

Abra `http://localhost:3000`. Use **localhost** para permitir a webcam no computador de desenvolvimento. Para acessar de outro dispositivo, sirva o site por HTTPS.

## Rodar na nuvem

**Site estático com HTTPS.** No Render, crie um Blueprint a partir deste repositório e selecione a branch `main`. O arquivo `render.yaml` configura o build e publica a pasta `dist`. Em outro provedor de sites estáticos, configure Node 24, use `npm ci --include=dev && npm test && npm run build` e publique `dist/` na raiz do domínio. Sirva arquivos `.wasm` como `application/wasm`.

**Servidor Node.** Na raiz do checkout, execute:

```sh
npm ci --include=dev
npm test
npm run build
npm start
```

O servidor escuta em `0.0.0.0:3000` e aceita as variáveis opcionais `HOST` e `PORT`. Coloque o endpoint atrás do HTTPS do provedor. A câmera usada será a do dispositivo de quem abriu a página. Em um ambiente Codex com encaminhamento SSH, encaminhe a porta remota 3000 para a mesma porta local e abra o endereço localhost no seu navegador.

**Contêiner.** Na raiz do projeto:

```sh
docker build -t trama-livestream .
docker run --rm -p 3000:3000 trama-livestream
```

No Codex Cloud, se o proxy usar a CA da sessão, construa com `docker build --secret id=proxy_ca,src="$CODEX_PROXY_CERT" -t trama-livestream .`. A CA fica disponível apenas na etapa de instalação.

## Como o corpo e a roupa se movem

Em cada quadro de entrada, o Trama captura a imagem, a pose e a máscara da mesma pessoa no mesmo instante. Fora da silhueta mantém o vídeo. Dentro dela, recupera pixels do cenário vistos anteriormente ou estima o preenchimento pelas cores vizinhas. Quando as bordas do fundo se alinham dos dois lados da silhueta, o preenchimento tenta dar continuidade a essas linhas. Desenha a referência sobre o fundo reconstruído. Se perder a pose, mantém a última composição válida até recuperar o rastreamento.

O MediaPipe Pose Landmarker Lite estima 33 pontos e uma máscara da pessoa na foto. Cada vértice de uma malha triangular recebe pesos dos segmentos corporais vizinhos. A cada pose recebida, o renderizador reposiciona esses vértices, ordena os triângulos pela profundidade estimada e desenha sobre eles a textura original. Nas articulações, a malha gira em torno do cotovelo ou joelho para conservar a espessura do membro durante a dobra. As cores próximas à silhueta ajudam a separar a roupa do fundo da foto. A altura de cada punho em relação ao tronco influencia a tração aplicada ao tecido do mesmo lado. A proximidade do punho com a lateral da roupa também desloca a malha localmente. O efeito usa a posição do punho no plano da foto, sem rastrear a pinça dos dedos.

Quando há um rosto detectável na foto e no quadro, o Face Landmarker fornece pontos para alinhar os traços da referência ao movimento da cabeça e do rosto. A resolução dos rostos e a oclusão limitam o detalhe. Um filtro temporal atenua a oscilação de pontos quase parados e reduz a suavização quando o gesto ganha velocidade. O filtro reinicia quando perde a pessoa ou quando há um salto no vídeo.

O estúdio processa os quadros decodificados na resolução da fonte, até 960 pixels no lado maior. Usa WebGL para desenhar os triângulos em lote quando disponível, com Canvas 2D como alternativa. A fluidez depende do dispositivo, da resolução e da detecção de rosto.

É uma deformação 2D de uma única vista. Com câmera em movimento ou fundo nunca visto, o preenchimento atrás da pessoa pode borrar ou deixar vestígios nas bordas. Braços cruzados, giros completos ou partes ocultas na foto podem esticar a textura. O controle de tecido é uma aproximação visual. Dobras novas, o verso da roupa e a física específica de cada material exigiriam outra representação. Com a webcam fixa, clique em **Capturar cenário vazio**, saia do quadro e volte quando a captura for confirmada. Isso fornece os pixels reais que estavam atrás do seu corpo e melhora a troca com roupas de larguras diferentes. A saída de transmissão é a janela renderizada no navegador.

## Ferramentas avaliadas

- O Deep-Live-Cam usa foto e vídeo para troca facial. Serviu de referência para o fluxo de câmera. [Projeto](https://github.com/hacksider/Deep-Live-Cam)
- O MediaPipe fornece o detector de corpo e a máscara usados aqui. O pacote npm de modelos distribui cópias dos modelos de corpo e rosto. O preparo confere os dois arquivos pelos SHA-256 publicados pelo Google. [Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/web_js) · [Manifesto do modelo](https://github.com/google-ai-edge/mediapipe-samples/blob/7046a547830ca51d9a94cee1cf712e65639737b3/examples/pose_landmarker/android/app/download_tasks.gradle.kts)
- O Pose Animator demonstra animação por esqueleto com personagens SVG preparados. O Trama vincula os pontos à textura da foto enviada. [Projeto](https://github.com/yemount/pose-animator)
- O Moore-AnimateAnyone combina referência e sequência de poses para gerar clipes com GPU. É uma alternativa para explorar renderização generativa offline. [Projeto](https://github.com/MooreThreads/Moore-AnimateAnyone)

## Verificar a instalação

`npm test` executa os testes do renderizador. Após o build, abra o site, experimente a demonstração, carregue uma foto e selecione um vídeo de movimento. O cenário deve acompanhar o vídeo e a referência deve ocupar o lugar da pessoa original. Ao perder a pose, confira que a imagem original não entra como substituta da composição. Ative o esqueleto para distinguir perda de rastreamento de distorção da malha. Se o detector falhar ao carregar, confira o suporte a WebGL 2 e se o site serve as pastas `/models/` e `/wasm/` geradas por `npm ci`.
