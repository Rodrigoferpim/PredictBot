from processamento.reajustar_dados import remover_resultado_concursos
from processamento.possibilidades import obter_possibilidades
from processamento.resultados import resultados_ordenados
from calculos.pesos import calcular_numero_pesos
from sorteios.sortear import sortear_numeros
from modelo.modelo import criar_modelo, prever_proximo_sorteio
from dados.dados import carregar_dados
from calculos.filtragem_estatistica import gerar_jogos_filtrados

from pandas import DataFrame
from typing import List

# Constantes da Lotofácil
NUM_DEZENAS = 25
NUM_SORTEADAS = 15


def gerar_jogos(prob_alvo: float = 0.0, num_jogos: int = 1) -> List[List[int]]:
    """
    Gera jogos previstos para o próximo concurso da Lotofácil, utilizando o modelo de ML
    e aplicando filtros estatísticos.

    :param prob_alvo: Probabilidade alvo (não mais usada diretamente, mantida para compatibilidade).
    :param num_jogos: Número de jogos a serem gerados.
    :return: Lista de jogos (listas de 15 dezenas) que passaram nos filtros.
    """

    # Carrega a base de dados
    dados = carregar_dados()

    if dados.empty:
        print("Erro: Não foi possível carregar a base de dados.")
        return []

    # Obtém o modelo e sua acuracidade
    # O modelo agora é um classificador multi-rótulo treinado com features estatísticas.
    # Usamos 5 passos de tempo (time_steps) para o modelo LSTM.
    TIME_STEPS = 5
    modelo, pontuacao = criar_modelo(dados, time_steps=TIME_STEPS)

    if modelo is None:
        print("Erro: Não foi possível criar o modelo.")
        return []

    # Gera jogos previstos e aplica a filtragem estatística
    # Passamos o número de passos de tempo para a função de previsão, se necessário.
    jogos_gerados = gerar_jogos_filtrados(modelo, dados, num_jogos)

    # A lógica de probabilidade e predição alvo foi simplificada, pois o foco
    # agora é na previsão dos 15 números e na filtragem estatística.

    print(f"\n--- Resultados da Previsão ---")
    if pontuacao > 0.0:
        print(f"Acurácia do Modelo (Teste): {pontuacao * 100:.2f}%")
    else:
        print("INFO: Modelo carregado de arquivo. Nenhuma nova pontuação de teste calculada.")
    print(f"Número de Jogos Gerados e Filtrados: {len(jogos_gerados)}")

    if jogos_gerados:
        print("\nJogos Previstos (Filtrados):")
        for i, jogo in enumerate(jogos_gerados):
            print(f"Jogo {i + 1}: {sorted(jogo)}")
    else:
        print("\nNenhum jogo gerado passou nos filtros estatísticos.")

    return jogos_gerados


if __name__ == '__main__':
    # Exemplo de execução
    gerar_jogos(num_jogos=1)  # Tenta gerar 1 jogo filtrado

    # NOTA: Para gerar mais jogos, a função 'gerar_jogos_filtrados' precisaria
    # de uma lógica mais robusta de amostragem baseada nas probabilidades de saída
    # do modelo, o que é um passo futuro de melhoria.
