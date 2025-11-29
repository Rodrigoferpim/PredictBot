from processamento.reajustar_dados import remover_resultado_concursos
from processamento.possibilidades import obter_possibilidades
from processamento.resultados import resultados_ordenados
from calculos.pesos import calcular_numero_pesos
from sorteios.sortear import sortear_numeros
from modelo.modelo import criar_modelo
from dados.dados import carregar_dados

from pandas import DataFrame

def gerar_jogos(prob_alvo, num_jogos):
    # Carrega a base de dados
    dados = carregar_dados()

    # Inicialização das variáveis
    jogos_gerados = []
    probabilidade = 0.00
    predicao_alvo = 0.00
    sorteados = list()
    procurando = 0

    # Obtém os pesos de cada dezena e um dicionário com as dezenas e seus pesos
    peso, numero_pesos = calcular_numero_pesos(dados)

    # Obtém o modelo e sua acuracidade
    modelo, pontuacao = criar_modelo(dados)

    # Carrega e reajusta os demais dados
    print()
    print(f'\033[1;33m[Carregando e reajustando os demais dados...]\033[m')
    print()

    possibilidades = obter_possibilidades()
    resultado_concursos = resultados_ordenados(dados)
    possibilidades_atualizada = remover_resultado_concursos(
                                                            possibilidades, 
                                                            resultado_concursos
                                                            )

    # Variável de verificação se o jogo gerado é aceitável
    jogo_aceito = False

    # Replica até que a probabilidade seja igual à probabilidade desejada
    # e o número de jogos gerados seja menor que o desejado
    while len(jogos_gerados) < num_jogos:

        # Atribui a sequência dos números sorteados
        sorteados = sortear_numeros(peso, numero_pesos)
        # Ordena a lista dos números sorteados
        jogo = sorted([numeros[0] for numeros in sorteados])

        # Cria o dataframe com os números sorteados para realizar a predição
        y_alvo = DataFrame(sorteados)
        y_alvo = y_alvo.iloc[:, 0].values
        y_alvo = y_alvo.reshape(1, 15)

        # Faz a predição da Classe/Alvo
        predicao_alvo = modelo.predict(y_alvo)

        # Achando a probabilidade
        predict_proba = modelo.predict(y_alvo)
        probabilidade = round((predict_proba[0][0] * 100), 1)

        # Verifica se o jogo é possível e se ainda não foi sorteado em algum concurso
        if probabilidade >= prob_alvo:
            jogo_aceito = [True if jogo in possibilidades_atualizada else False]
        else:
            jogo_aceito = False

        # Conta quantas vezes procurou a sequência até atingir a probabilidade desejada
        procurando += 1

        # Formata a sequência de números sorteados para ser imprimida na tela
        sequencia = [str(numero[0]).zfill(2) for numero in sorteados]

        # Se o jogo é aceitável, adiciona à lista de jogos gerados
        if jogo_aceito:
            jogos_gerados.append(jogo)
            # print(f'Jogo {len(jogos_gerados)} gerado com sucesso:')
            # print(f'Probabilidade: {probabilidade}%')
            # print(f'Sequência: {sequencia}')
            # print('-' * 50)

        # Se o jogo não é aceitável, zera a probabilidade para gerar novo jogo
        if not jogo_aceito:
            probabilidade = 0.0

    return jogos_gerados

# Exemplo de uso
probabilidade_desejada = 100.0  # Probabilidade alvo em %
numero_de_jogos = 12
  # Número de jogos a serem gerados

jogos = gerar_jogos(probabilidade_desejada, numero_de_jogos)

for indice, valor in enumerate(jogos):
    if(indice < len(jogos) - 1):
        print(f'[{", ".join(str(num).zfill(1) for num in valor)}],')
    else:
        print(f'[{", ".join(str(num).zfill(1) for num in valor)}]')

