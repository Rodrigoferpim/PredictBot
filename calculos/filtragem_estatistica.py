import pandas as pd
import numpy as np
from typing import List, Tuple
from random import sample

# Constantes (importadas de jogar.py ou definidas globalmente)
NUM_DEZENAS = 25
NUM_SORTEADAS = 15
DEZENAS = list(range(1, NUM_DEZENAS + 1))


def is_prime(n: int) -> bool:
    """Verifica se um número é primo."""
    if n < 2:
        return False
    for i in range(2, int(n ** 0.5) + 1):
        if n % i == 0:
            return False
    return True


def gerar_jogos_filtrados(modelo, base_dados: pd.DataFrame, num_jogos: int = 1) -> List[List[int]]:
    """
    Gera jogos previstos, aplicando filtros estatísticos para aumentar a plausibilidade.

    Args:
        modelo: O modelo Keras/TensorFlow treinado.
        base_dados: DataFrame com os dados históricos.
        num_jogos: Número de jogos a serem gerados.

    Returns:
        Lista de jogos (listas de 15 dezenas) que passaram nos filtros.
    """

    # 1. Previsão de Probabilidades
    from modelo.modelo import prever_proximo_sorteio
    probabilidades = prever_proximo_sorteio(modelo, base_dados)

    # 2. Preparação para Seleção
    # Cria uma lista de tuplas (probabilidade, dezena)
    dezenas_probabilidade = sorted(
        [(probabilidades[i], i + 1) for i in range(NUM_DEZENAS)],
        key=lambda x: x[0],
        reverse=True
    )

    # Dezenas mais prováveis (as 15 com maior probabilidade)
    dezenas_mais_provaveis = [dezena for prob, dezena in dezenas_probabilidade[:NUM_SORTEADAS]]

    # 3. Geração e Filtragem de Jogos
    jogos_sugeridos = []
    MAX_TENTATIVAS = 5000
    tentativas = 0

    # Obtém o último concurso para o filtro de repetição
    try:
        # A base_dados agora tem as colunas renomeadas para 'b1' a 'b15'
        colunas_dezenas = [f'b{i}' for i in range(1, NUM_SORTEADAS + 1)]
        ultimo_concurso = base_dados.iloc[-1][colunas_dezenas].tolist()
        ultimo_concurso = [int(d) for d in ultimo_concurso]
    except Exception:
        ultimo_concurso = []

    while len(jogos_sugeridos) < num_jogos and tentativas < MAX_TENTATIVAS:
        tentativas += 1

        # Estratégia de Amostragem SIMPLIFICADA:
        # Usamos as 15 dezenas mais prováveis como o jogo candidato.
        dezenas_candidatas = dezenas_mais_provaveis

        # --- Aplicação dos Filtros Estatísticos (Ajustados e Relaxados) ---

        # 4.1. Filtro de Repetição (Ideal: 8 a 10 dezenas repetidas)
        repetidas = sum(1 for d in dezenas_candidatas if d in ultimo_concurso)
        if not (7 <= repetidas <= 11):  # Relaxado para 7-11
            continue

        # 4.2. Filtro de Soma (Ideal: 180 a 220)
        soma = sum(dezenas_candidatas)
        if not (170 <= soma <= 230):  # Relaxado para 170-230
            continue

        # 4.3. Filtro de Pares/Ímpares (Ideal: 7/8 ou 8/7)
        pares = sum(1 for d in dezenas_candidatas if d % 2 == 0)
        impares = NUM_SORTEADAS - pares
        if not (pares in [6, 7, 8, 9] and impares in [6, 7, 8, 9]):  # Relaxado para 6-9
            continue

        # 4.4. Filtro de Primos (Ideal: 4 a 6)
        primos = sum(1 for d in dezenas_candidatas if is_prime(d))
        if not (3 <= primos <= 7):  # Relaxado para 3-7
            continue

        # 4.5. Filtro de Múltiplos de 3 (Ideal: 4 a 6)
        multiplos_de_3 = sum(1 for d in dezenas_candidatas if d % 3 == 0)
        if not (3 <= multiplos_de_3 <= 7):  # Relaxado para 3-7
            continue

        # 5. Jogo Válido
        jogo_final = sorted(dezenas_candidatas)
        if jogo_final not in jogos_sugeridos:
            jogos_sugeridos.append(jogo_final)

    if len(jogos_sugeridos) == 0:
        print(
            f"AVISO: Não foi possível gerar jogos filtrados com os critérios atuais após {MAX_TENTATIVAS} tentativas. Retornando o jogo mais provável sem filtros.")
        # Retorna o jogo mais provável (as 15 dezenas com maior probabilidade)
        jogo_mais_provavel = sorted(dezenas_mais_provaveis)
        return [jogo_mais_provavel]

    return jogos_sugeridos
