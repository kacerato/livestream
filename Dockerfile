FROM node:24-bookworm-slim AS build
WORKDIR /app
COPY package*.json ./
COPY scripts/prepare-assets.js scripts/
RUN --mount=type=secret,id=proxy_ca \
    if [ -f /run/secrets/proxy_ca ]; then export NODE_EXTRA_CA_CERTS=/run/secrets/proxy_ca; fi && npm ci
COPY . .
RUN npm test && npm run build

FROM node:24-bookworm-slim
WORKDIR /app
COPY --from=build --chown=node:node /app/dist dist/
COPY --from=build --chown=node:node /app/scripts/serve.js scripts/
COPY --from=build --chown=node:node /app/package.json ./
ENV NODE_ENV=production PORT=3000
USER node
EXPOSE 3000
CMD ["node", "scripts/serve.js"]
