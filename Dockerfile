# syntax=docker/dockerfile:1

FROM golang:1.26-alpine AS builder

WORKDIR /src
COPY go.mod go.sum ./
RUN go mod download

COPY cmd/ ./cmd/
COPY internal/ ./internal/
COPY proto/ ./proto/

RUN CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" -o /out/shuttle-server ./cmd/server

FROM alpine:3.21

RUN apk add --no-cache ca-certificates \
	&& adduser -D -h /app shuttle

WORKDIR /app
COPY --from=builder /out/shuttle-server /usr/local/bin/shuttle-server

USER shuttle

EXPOSE 8080 50051

ENTRYPOINT ["shuttle-server"]
CMD ["--config", "/app/config.json", "--http-port", "8080", "--grpc-port", "50051"]
