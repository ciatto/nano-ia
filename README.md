# CIATTO Nano IAs

Família de modelos pequenos e especializados para execução local. Cada modelo tem sua própria função, versão, pesos e executável em Rust.

| Modelo | Função | Versão |
|---|---|---|
| [Nano Configuração](models/configuration/0.4.13/README.md) | Configuração local, FAQ, confirmação e esclarecimento em Rust | 0.4.13 experimental |
| [Nano Intent](models/intent/0.1.0/MODEL_CARD.md) | Classificar pedidos curtos em português, inglês e espanhol, com opção de recusar desconhecidos | 0.1.0 experimental |

## Teste o modelo treinado

```sh
cd models/intent/0.1.0
cargo test --offline
cargo run --offline --quiet -- predict 'qual a minha posição na fila de tarefas'
cargo run --offline --quiet -- eval
```

O Nano Intent usa apenas exemplos sintéticos novos. [Baixe os pesos](models/intent/0.1.0/model/ciatto-nano-intent-0.1.0.tsv) (1.733 bytes) ou veja na ficha como reproduzir o treinamento byte a byte. Ainda é pesquisa, sem validação em tráfego real e sem implantação em produção.

A demo de regras da raiz (`cargo run --offline -- 'status da fila'`) permanece como referência simples, não como modelo treinado. A família Nano Configuração inclui somente exportações Nano autorizadas: código Rust, pesos treinados com dados sintéticos e evidências revisadas, sem dados privados de clientes ou infraestrutura.

## Contribua

Leia o [guia de contribuição](CONTRIBUTING.md) e comece pela [issue #1](https://github.com/ciatto/nano-ia/issues/1). A licença formal de redistribuição do repositório ainda será definida.

## Nano Configuração — Rust First

[Modelos, pesos reais, checkpoints, dados sintéticos e instruções de reprodução](models/configuration/0.4.13/README.md). O desenvolvimento específico de Nano IA continua neste repositório, com versões experimentais separadas de promoção operacional.

## Apoie o projeto

**Se a Nano tirou uma tarefa repetitiva do seu caminho, ajude a tirar a próxima.** Seu apoio ajuda a testar novas habilidades e a manter a Nano leve e capaz de rodar offline, pra que mais gente possa automatizar o trabalho do dia a dia.

- **Pix (chave e-mail):** `pix@ciatto.com.br`
- **PayPal (e-mail do destinatário):** `paypal@ciatto.com.br`

A contribuição é voluntária e não é necessária para usar o projeto. Confira o destinatário no seu aplicativo antes de confirmar a transferência.

Se preferir ajudar de outro jeito, conte como usou o projeto, relate um erro ou melhore um exemplo. Para agentes, o [guia de contribuição](AGENTS.md#contribuir-depois-de-usar) explica como sugerir apoio depois de um uso bem-sucedido.

### Pix pelo app do banco

<img src=".github/apoio-pix.svg" alt="QR Pix da CIATTO, contribuição voluntária sem valor fixo" width="200" />

No app do seu banco, abra **Pix → Pagar com QR Code**, leia a imagem, confira o destinatário e escolha o valor. Para pagar no mesmo celular, use **Pix Copia e Cola** com este código:

```text
00020126390014br.gov.bcb.pix0117pix@ciatto.com.br5204000053039865802BR5906CIATTO6005NATAL62070503***63048352
```

### PayPal em dólar (USD)

[**Abrir o checkout oficial do PayPal**](https://www.paypal.com/ncp/payment/897MSXHNAQ6EA)

<img src=".github/apoio-paypal.svg" alt="QR para abrir o checkout oficial de apoio da CIATTO pelo PayPal, com valor livre em dólar" width="200" />

O link e o QR abrem a mesma página da CIATTO no PayPal. Escolha o valor em dólares e confirme apenas se quiser contribuir. Não é assinatura nem pagamento recorrente.
