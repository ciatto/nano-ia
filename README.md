# Nano IA

Experimentos da CIATTO com modelos pequenos, execução local em Rust e avaliações reproduzíveis. O objetivo é resolver decisões estreitas sem depender de uma API de IA, como reconhecer uma intenção conhecida ou devolver `unknown` quando o pedido for ambíguo.

**Estado atual:** pesquisa, sem implantação produtiva. A demonstração abaixo usa correspondência exata de frases inventadas. **Não é um modelo treinado**, não é um benchmark e não carrega pesos. Os experimentos, datasets e pesos internos continuam no Ciatto Lab.

## Rode localmente

Requisitos: Rust e Cargo. Não há dependências externas, chaves ou conta CIATTO.

```sh
cargo test --offline
cargo run --offline -- "¿Estado de la cola?"
cargo run --offline -- "fila ou manual?"
```

O primeiro exemplo de execução retorna `queue_status`; o segundo retorna `unknown`. A demo nunca consulta ou aciona uma ferramenta.

## Contribua

Comece pela [issue #1](https://github.com/ciatto/nano-ia/issues/1): melhore a classificação de frases ambíguas sem aumentar a Nano nem reduzir as recusas corretas. Para detalhes sobre testes e dados, veja [CONTRIBUTING.md](CONTRIBUTING.md).

A licença de distribuição do código público será definida separadamente. A abertura deste repositório não altera a licença do código ou dos artefatos do Lab.
