# Parecer interno para Physical Review Research

**Detecting the Arrow of Time in Gaussian Random Fields Near Criticality**

**Decisão sugerida** — Encerrar a revisão matemática do resultado central sob as hipóteses explicitadas, condicionar o envio à validação do autor e apresentar a contribuição como um limiar físico de observação. Esta auditoria é uma segunda derivação assistida por IA com implementação independente no mesmo ambiente. Não equivale à revisão de um segundo pesquisador.

## 1. Originalidade

O Teorema 4 de [Schmidt et al., NeurIPS 2018](https://arxiv.org/abs/1804.11285) já usa o vetor de treinamento multiplicado pelo rótulo. Em [Hall e Pham, 2010](https://doi.org/10.1214/09-AOS736), a separação por centroides também se beneficia de dimensões elevadas. Não reivindicar prioridade da regra, do aprendizado com um exemplo ou da concentração estatística. Aqui o vetor final tem dimensão dois, sua lei envolve produtos gaussianos e a replicação está nos planos independentes de Fourier.

A estimativa de movimento por correlações tem antecedentes em [Potters e Bialek, 1994](https://doi.org/10.1051/jp1:1994219). O uso de aprendizado para classificar trajetórias pelo sentido temporal já aparece em [Seif, Hafezi e Jarzynski](https://doi.org/10.1038/s41567-020-1018-2). A concentração usada no suplemento é uma aplicação de [Rudelson e Vershynin, 2013](https://doi.org/10.1214/ECP.v18-2865). A decomposição espectral da irreversibilidade também precede o trabalho, por exemplo em [Seara et al.](https://doi.org/10.1038/s41467-020-20281-2).

A busca dirigida por classificação gaussiana com um exemplo, correlação de movimento, inferência temporal e limiares de Fourier não identificou nos textos consultados a combinação exata demonstrada aqui. Não se trata de uma revisão sistemática nem de certificado de prioridade. A formulação defensável é que, sob o filtro e a deriva especificados, uma regra conhecida aplicada à estatística de áreas atinge o mesmo limiar de consistência espacial do oráculo. Esse limiar varia com a massa mesmo quando a fração de dissipação observada tende a zero.

## 2. Verificação independente

Atribuir duas coordenadas reais a cada plano e contar o plano apenas uma vez em U e H. A soma V usa as duas coordenadas. Sob reversão, o sinal da área muda. O alinhamento pelo rótulo elimina o sinal comum. A independência é condicional à deriva compartilhada. A simetria do disco vale nas somas quadráticas pares, ainda que se escolha um único representante por plano. As cotas explícitas, o resto de Taylor e a prova exponencial estão na seção V do suplemento. A chance sem rótulo requer simetria de sinal ou um enunciado minimax sobre orientações opostas.

A implementação audit_pair.py usa exponenciais matriciais e covariâncias conjuntas em 12 verificações. O maior erro absoluto dividido por um mais o módulo da referência foi 2,89 vezes 10 elevado a −11 ou menos. O teste cartesiano usa 4096 réplicas por condição com quadros efetivamente trocados. Consulte audit_pair.csv. A perturbação cúbica quase desaparece no disco estudado. A mudança de 30 graus e os controles de perda de transferência são testes mais exigentes. As comparações são exploratórias, sem correção simultânea. A nova prova cobre frequências ímpares próximas, sem alterar a independência dos planos. Uma perturbação que introduza acoplamento modal exige outra análise.

## 3. Rodgers

Consultei a [transcrição integral do texto](https://www.academia.edu/173608272/Minimum_Dissipation_from_Scalar_Gaussian_Spectra_and_Finite_Lag_Bounds_for_Incomplete_Observations), da definição da classe admissível ao apêndice e referências. O [DOI indicado](https://doi.org/10.5281/zenodo.22434924) também aparece na referência 14 do [trabalho posterior sobre relógios estocásticos](https://hexagonmath.org/pdf/2612.01799v1). Não foi possível comparar o arquivo original do Zenodo com a cópia consultada. A checagem é de escopo e especialização algébrica, sem certificação independente de todas as provas de Rodgers.

A redução do Teorema 2.3 e o mínimo do Teorema 3.1 tratam de realizações OU finito-dimensionais estáveis de espectros escalares contínuos com difusão positiva definida e leitura linear instantânea. Para uma coordenada do plano, a substituição da seção VIII do suplemento dá exatamente a taxa do plano. O Corolário 3.2 contém a obstrução de semigrupo. A Eq. (1.3) e a seção 4 impõem condições de amplitude limitada para o limite quantitativo a defasagens finitas. A seção 5.1 exemplifica uma trajetória escalar reversível com fonte dissipativa. A seção 6 trata da paridade física e da memória do instrumento. O mínimo do presente artigo restringe as frequências compatíveis com uma transição amostrada especificada. Não generalizar para qualquer fonte oculta. O diagnóstico de autocorrelação negativa é conhecimento anterior.

## 4. Alcance

O resultado com um rótulo foi demonstrado para o campo local bidimensional. As fórmulas em d dimensões pressupõem planos gaussianos independentes, janela de massa e cotas angulares uniformes e intervalo fixo. Os 54 percursos numéricos foram escolhidos a partir dos expoentes previstos. Não constituem estimativas cegas de universalidade. Uma extensão a modelos não lineares exige controlar a dependência entre votos, cumulantes de ordem superior e a razão de verossimilhanças. Nem o custo de sensores locais nem a optimalidade entre todas as medições foram demonstrados.

## 5. Fechamento editorial

- [PRResearch](https://journals.aps.org/prresearch/authors) — o arquivo usa longbibliography e os 40 itens gerados têm campo de título. Confirmar nome, afiliação, eventuais colaboradores, financiamento e contribuições.
- [Dados e software](https://journals.aps.org/authors/data-availability-statements) — o texto pressupõe envio do pacote de reprodução. Para depósito externo, incluir o identificador real após o depósito. Não publicar as notas internas junto com o pacote.
- [Conflitos](https://journals.aps.org/authors/style-basics) — completar a declaração pessoal em Declarations.tex.
- [Uso de IA](https://journals.aps.org/authors/appropriate-use-ai-tools) — informar versões efetivamente utilizadas, direção e verificações realizadas pelo autor. A assistência abrangeu pesquisa, interpretação, código, cálculos, figuras e redação. Preservar os registros. O arquivo inclui campos entre colchetes para evitar atribuir validação humana sem confirmação.
- Não enviar a versão com os campos provisórios. Recompilar após preencher e conferir os dados. A verificação deste ciclo concentrou-se no teorema, em sua reprodução, nas reivindicações de alcance e na bibliografia correspondente.
