# Trama · Estúdio de movimento

Use uma foto de corpo inteiro como personagem e controle sua pose com a webcam ou com um vídeo. A aplicação roda em português no navegador. A foto, o vídeo e os quadros da câmera ficam no dispositivo. O servidor entrega os arquivos do site, o WebAssembly e o modelo de pose.

## Experimentar

1. Abra o estúdio. Uma ilustração animada permite experimentar o controle **Movimento do tecido** e visualizar o esqueleto sem usar a câmera.
2. Carregue uma foto frontal de uma pessoa, da cabeça aos pés, com braços afastados e fundo contrastante. O estúdio detecta a pose e recorta a silhueta.
3. Selecione a câmera e permita o acesso ou escolha um vídeo com uma pessoa em movimento. Enquadre também os pés. Levante um braço e ajuste o tecido para observar a mudança na manga e na lateral do tronco. Depois, aproxime o punho da lateral da roupa e desloque-o para observar a tração local.
4. Use tela cheia para ampliar a saída. Para transmitir, capture a janela do navegador no OBS e configure o destino da live no próprio OBS.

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

O MediaPipe Pose Landmarker Lite estima 33 pontos e uma máscara da pessoa na foto. Cada vértice de uma malha triangular recebe pesos dos segmentos corporais vizinhos. A cada pose recebida, o renderizador reposiciona esses vértices, ordena os triângulos pela profundidade estimada e desenha sobre eles a textura original. A altura de cada punho em relação ao tronco influencia a tração aplicada ao tecido do mesmo lado. A proximidade do punho com a lateral da roupa também desloca a malha localmente. O efeito usa a posição do punho no plano da foto, sem rastrear a pinça dos dedos.

É uma deformação 2D de uma única vista. Braços cruzados, giros completos ou partes ocultas na foto podem esticar a textura. O controle de tecido é uma aproximação visual. Dobras novas, o verso da roupa e a física específica de cada material exigiriam outra representação. A saída de transmissão é a janela renderizada no navegador.

## Ferramentas avaliadas

- O Deep-Live-Cam usa foto e vídeo para troca facial. Serviu de referência para o fluxo de câmera. [Projeto](https://github.com/hacksider/Deep-Live-Cam)
- O MediaPipe fornece o detector de corpo e a máscara usados aqui. O pacote npm de modelos distribui uma cópia do Lite. O preparo confere seu SHA-256 contra o valor publicado no repositório do Google. [Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker/web_js) · [Manifesto do modelo](https://github.com/google-ai-edge/mediapipe-samples/blob/7046a547830ca51d9a94cee1cf712e65639737b3/examples/pose_landmarker/android/app/download_tasks.gradle.kts)
- O Pose Animator demonstra animação por esqueleto com personagens SVG preparados. O Trama vincula os pontos à textura da foto enviada. [Projeto](https://github.com/yemount/pose-animator)
- O Moore-AnimateAnyone combina referência e sequência de poses para gerar clipes com GPU. É uma alternativa para explorar renderização generativa offline. [Projeto](https://github.com/MooreThreads/Moore-AnimateAnyone)

## Verificar a instalação

`npm test` executa os testes do renderizador. Após o build, abra o site, experimente a demonstração, carregue uma foto e selecione um vídeo de movimento. O recorte deve acompanhar o vídeo. Ative o esqueleto para distinguir perda de rastreamento de distorção da malha. Se o detector falhar ao carregar, confira o suporte a WebGL 2 e se o site serve as pastas `/models/` e `/wasm/` geradas por `npm ci`.
