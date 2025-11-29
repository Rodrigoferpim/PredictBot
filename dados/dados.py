import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from typing import Tuple, List

# Constantes da Lotofácil
NUM_DEZENAS = 25
NUM_SORTEADAS = 15
DEZENAS = list(range(1, NUM_DEZENAS + 1))


def is_prime(n: int) -> bool:
    """Verifica se um número é primo."""
    if n < 2:
        return False
    for i in range(2, int(np.sqrt(n)) + 1):
        if n % i == 0:
            return False
    return True


def carregar_dados(caminho: str = 'base/base_dados.xlsx', guia: str = 'Importar_Ciclo') -> pd.DataFrame:
    """
    Importa os dados da planilha do Excel gerando o dataframe da base de dados.

    NOTA: O arquivo base_dados.xlsx deve conter as colunas 'Concurso' e 'Bola1' a 'Bola15'.
    """
    try:
        # Carrega o arquivo de dados real
        dados = pd.read_excel(caminho, sheet_name=guia)

        # 1. Limpa os nomes das colunas (remove espaços e converte para minúsculas)
        dados.columns = dados.columns.str.strip().str.lower()

        # 2. Renomeia as colunas de dezenas para o formato esperado (Bola1, Bola2, ...)
        colunas_map = {}
        for i in range(1, NUM_SORTEADAS + 1):
            # Tenta encontrar a coluna que é exatamente 'b' + número (ex: b1, b2, ...)
            coluna_encontrada = [col for col in dados.columns if col == f'b{i}']
            if coluna_encontrada:
                colunas_map[coluna_encontrada[0]] = f'Bola{i}'

        # Se não encontrou as colunas pelo nome, tenta a abordagem mais simples: as últimas 15 colunas
        if len(colunas_map) != NUM_SORTEADAS:
            print("AVISO: Colunas 'BolaX' não encontradas. Assumindo que as últimas 15 colunas são as dezenas.")
            colunas_existentes = dados.columns.tolist()
            if len(colunas_existentes) >= NUM_SORTEADAS:
                colunas_dezenas_existentes = colunas_existentes[-NUM_SORTEADAS:]
                colunas_map = {colunas_dezenas_existentes[i]: f'Bola{i + 1}' for i in range(NUM_SORTEADAS)}
            else:
                raise ValueError("O arquivo Excel não possui colunas suficientes para as 15 dezenas.")

        dados = dados.rename(columns=colunas_map)

        # 3. Garante que as colunas de dezenas sejam tratadas como inteiros
        colunas_bolas = [f'Bola{j}' for j in range(1, NUM_SORTEADAS + 1)]
        dados[colunas_bolas] = dados[colunas_bolas].astype(int)

        return dados.sort_values(by='concurso').reset_index(drop=True)
    except FileNotFoundError:
        print(f"ERRO CRÍTICO: Arquivo de dados não encontrado em {caminho}. Verifique o caminho e a estrutura.")
        return pd.DataFrame()
    except Exception as e:
        print(f"ERRO CRÍTICO ao carregar dados: {e}")
        return pd.DataFrame()


def engenharia_de_features(base_dados: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Cria as features (X) e a variável alvo (Y) para o modelo de classificação multi-rótulo.
    X: Features do concurso N.
    Y: Variável alvo (15 dezenas sorteadas) do concurso N+1.
    """
    if base_dados.empty:
        return pd.DataFrame(), pd.DataFrame()

    # 1. Variável Alvo (Y) - Dezenas sorteadas no concurso N+1
    # Y será um DataFrame de 0s e 1s (25 colunas)
    y_data = []
    for i in range(1, len(base_dados)):
        # Dezenas sorteadas no concurso N+1
        sorteio_n_mais_1 = base_dados.iloc[i][[f'Bola{j}' for j in range(1, NUM_SORTEADAS + 1)]].tolist()

        # Cria o vetor de 25 posições (target)
        target_vector = [1 if dezena in sorteio_n_mais_1 else 0 for dezena in DEZENAS]
        y_data.append(target_vector)

    y = pd.DataFrame(y_data, columns=[f'D{d}' for d in DEZENAS])

    # 2. Features (X) - Estatísticas do concurso N
    x_data = []

    # Iteramos até o penúltimo concurso, pois o último não tem um N+1 para ser o Y
    for i in range(len(base_dados) - 1):
        sorteio_n = base_dados.iloc[i][[f'Bola{j}' for j in range(1, NUM_SORTEADAS + 1)]].tolist()

        features = {}

        # 2.1. Frequência Histórica (Cumulative Frequency)
        # Calcula a frequência de cada dezena até o concurso N
        frequencia_historica = base_dados.iloc[:i + 1][
            [f'Bola{j}' for j in range(1, NUM_SORTEADAS + 1)]].stack().value_counts().reindex(DEZENAS, fill_value=0)
        for d in DEZENAS:
            features[f'FreqHist_D{d}'] = frequencia_historica.get(d, 0)

        # 2.2. Frequência de Atraso (Delay Frequency)
        # Númer        # 2.2. Frequência de Atraso (Delay Frequency)
        atraso = {}

        # Cria uma matriz booleana onde True indica que a dezena foi sorteada naquele concurso
        # A função apply está sendo usada para garantir que a comparação seja feita corretamen        # Cria uma matriz booleana onde True indica que a dezena foi sorteada naquele concurso
        # A função apply está sendo usada para garantir que a comparação seja feita corretament        # Cria uma matriz booleana onde True indica que a dezena foi sorteada naquele concurso
        matriz_sorteio = base_dados[[f'Bola{j}' for j in range(1, NUM_SORTEADAS + 1)]].apply(
            lambda row: [d in row.values for d in DEZENAS], axis=1, result_type='expand'
        )
        matriz_sorteio.columns = [f'Dezena_{d}' for d in DEZENAS]

        # Calcula o atraso para cada dezena
        for d in DEZENAS:
            coluna_dezena = f'Dezena_{d}'

            # Encontra o índice do último True (último sorteio)
            indices_sorteio = matriz_sorteio[coluna_dezena].iloc[:i + 1][
                matriz_sorteio[coluna_dezena].iloc[:i + 1]].index

            if not indices_sorteio.empty:
                # O atraso é a diferença entre o concurso atual e o último sorteio
                ultimo_indice = indices_sorteio[-1]
                ultimo_concurso = base_dados.loc[ultimo_indice, 'concurso']
                atraso[f'Atraso_D{d}'] = base_dados.iloc[i]['concurso'] - ultimo_concurso
                # Se a dezena nunca foi sorteada, o atraso é o número do concurso atual
                atraso[f'Atraso_D{d}'] = base_dados.iloc[i]['concurso']

        features.update(atraso)
        # 2.3. Padrões de Repetição (Repetition Patterns)
        # Quantidade de números repetidos do concurso N-1 no concurso N
        if i > 0:
            sorteio_n_menos_1 = base_dados.iloc[i - 1][[f'Bola{j}' for j in range(1, NUM_SORTEADAS + 1)]].tolist()
            repeticoes = len(set(sorteio_n) & set(sorteio_n_menos_1))
        else:
            repeticoes = 0  # Não há concurso N-1
        features['Repeticoes_N_menos_1'] = repeticoes

        # 2.4. Soma dos Números (Sum of Numbers)
        features['Soma_Numeros'] = sum(sorteio_n)

        # 2.5. Par/Ímpar e Primo (Even/Odd and Prime)
        pares = sum(1 for d in sorteio_n if d % 2 == 0)
        impares = NUM_SORTEADAS - pares
        primos = sum(1 for d in sorteio_n if is_prime(d))

        features['Contagem_Pares'] = pares
        features['Contagem_Impares'] = impares
        features['Contagem_Primos'] = primos

        x_data.append(features)

    x = pd.DataFrame(x_data)

    # Normalização das features (simples Min-Max para este exemplo)
    # Excluímos as colunas de Concurso e as dezenas sorteadas
    colunas_para_normalizar = [col for col in x.columns if col not in ['concurso']]
    x[colunas_para_normalizar] = x[colunas_para_normalizar].apply(
        lambda col: (col - col.min()) / (col.max() - col.min()), axis=0)

    # O X e Y devem ter o mesmo número de linhas (len(base_dados) - 1)
    # X contém as features do concurso N, Y contém o resultado do concurso N+1
    return x, y


def create_sequences(x: np.ndarray, y: np.ndarray, time_steps: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cria sequências de tempo (time-series) a partir dos dados.
    """
    Xs, Ys = [], []
    for i in range(len(x) - time_steps):
        # Sequência de features (X) do concurso N ao N + time_steps - 1
        Xs.append(x[i:(i + time_steps)])
        # Variável alvo (Y) do concurso N + time_steps
        Ys.append(y[i + time_steps])
    return np.array(Xs), np.array(Ys)


def dividir_dados(x: pd.DataFrame, y: pd.DataFrame, tm_teste: float = 0.1, seed: int = 12, time_steps: int = 5) -> \
Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """
    Divide a base de dados em treino e teste.
    """
    if x.empty or y.empty:
        return np.array([]), np.array([]), np.array([]), np.array([]), 0

    # O modelo LSTM espera uma entrada 3D (amostras, passos de tempo, features)
    # Convertendo para numpy arrays
    x_array = x.values
    y_array = y.values

    # 1. Criação das sequências de tempo
    x_seq, y_seq = create_sequences(x_array, y_array, time_steps)

    # 2. Divisão em treino e teste
    # O tamanho do conjunto de teste é baseado no número de amostras sequenciais
    test_size_samples = int(tm_teste * len(x_seq))

    x_treino = x_seq[:-test_size_samples]
    y_treino = y_seq[:-test_size_samples]

    x_teste = x_seq[-test_size_samples:]
    y_teste = y_seq[-test_size_samples:]

    # O total de atributos é o número de colunas em X (features)
    total_atributos = x_seq.shape[2]

    return x_treino, x_teste, y_treino, y_teste, total_atributos, time_steps

# A função carregar_dados original não é mais necessária, mas mantida para referência.
# A função preparar_dados original foi substituída por engenharia_de_features.
# A função dividir_dados foi atualizada.