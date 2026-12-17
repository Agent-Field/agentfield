FROM golang:1.23-alpine AS build
WORKDIR /src
COPY sdk/go /src/sdk/go
COPY integrations/floo/node /src/integrations/floo/node
WORKDIR /src/integrations/floo/node
RUN go build -o /out/floo-node ./cmd/floo-node

FROM alpine:3.21
RUN adduser -D -u 10001 agentfield
USER agentfield
COPY --from=build /out/floo-node /floo-node
EXPOSE 8015
ENTRYPOINT ["/floo-node"]
