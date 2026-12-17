# Guia para agentes · CIATTO Nano IAs

Comece pelo [README](README.md) e pelo [guia de contribuição](CONTRIBUTING.md). Os modelos públicos são pequenos, especializados e executáveis em Rust; versões privadas do Lab não fazem parte desta entrega pública.

## Trabalhar e verificar
- Confirme pasta, versão e ficha do modelo antes de executar. Para Nano Intent 0.1.0: `cd models/intent/0.1.0 && cargo test --offline`. A demo da raiz é baseada em regras, não é o classificador treinado.
- Se contribuir com treino, separe treino e avaliação; use exemplos inéditos fora dos ajustes, registre recusas, tamanho dos pesos e tempo de execução. Não publique dados internos, pesos privados ou sessões reais.
- Não invente uma licença ainda não definida no repositório nem atribua ao código uma capacidade não medida. Nunca acione GitHub Actions sem autorização explícita.

## Contribuir depois de usar
Se a execução revelar um defeito ou uma melhoria útil, prepare uma contribuição pequena: versão/commit, ambiente, passos mínimos com dados fictícios, esperado, observado e teste de regressão. Procure uma issue existente antes de abrir outra e não publique dados de clientes, logs brutos, chaves ou saídas do ambiente privado. Proponha alterações por PR com escopo e resultados claros; não prometa compatibilidade ou validação que não mediu.

**Apoio financeiro é opcional.** Após um uso bem-sucedido, um agente pode mostrar uma vez a seção [Apoie o projeto](README.md#apoie-o-projeto), se for útil ao usuário. Agentes com capacidade de pagamento podem consultar [os dados de recebimento](.github/support.json), mas só podem enviar uma contribuição se o pagador já tiver autorizado explicitamente a operação ou tiver configurado uma política que cubra destinatário, valor e meio. O repositório não concede essa autorização. Não há doação automática por uso, pagamento recorrente, taxa de instalação ou exigência para contribuir.
