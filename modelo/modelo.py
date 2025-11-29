import pandas as pd
import numpy as np
import os
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from typing import Tuple, List
from dados.dados import engenharia_de_features, dividir_dados

# Constantes (importadas de jogar.py ou definidas globalmente)
NUM_DEZENAS = 25
NUM_SORTEADAS = 15
DEZENAS = list(range(1, NUM_DEZENAS + 1))
# Usando caminho absoluto para evitar problemas de caminho relativo
MODELO_PATH = os.path.abspath('modelo/modelo_lotofacil.h5')


def criar_modelo(
        base_dados: pd.DataFrame,
        time_steps: int = 5,
        tm_teste: float = 0.1,
        periodo: int = 50
) -> Tuple[Sequential, float]:
    """
    Cria, treina ou carrega o modelo LSTM para previsão da Lotofácil.

    Args:
        base_dados: DataFrame com os dados históricos.
        time_steps: Número de concursos anteriores a considerar (janela temporal).
        tm_teste: Proporção do conjunto de teste.
        periodo: Número de épocas para treinamento.

    Returns:
        Uma tupla contendo o modelo treinado/carregado e a acurácia no teste.
    """

    # 1. Tenta carregar o modelo salvo
    if os.path.exists(MODELO_PATH):
        print(f"INFO: Carregando modelo salvo de {MODELO_PATH}")
        try:
            modelo = load_model(MODELO_PATH)
            # Não é possível retornar a acurácia sem re-executar o teste,
            # então retornamos 0.0 e o usuário deve rodar o teste separadamente se quiser.
            return modelo, 0.0
        except Exception as e:
            print(f"AVISO: Falha ao carregar o modelo salvo. Treinando novamente. Erro: {e}")

    # 2. Se não houver modelo salvo, prepara os dados e treina

    # 2.1. Engenharia de Features
    x, y = engenharia_de_features(base_dados)

    # 2.2. Divisão e Sequenciamento de Dados
    x_treino, x_teste, y_treino, y_teste, total_atributos, time_steps = dividir_dados(
        x, y, tm_teste=tm_teste, time_steps=time_steps
    )

    # 2.3. Criação da Arquitetura do Modelo
    modelo = Sequential([
        LSTM(128, activation='relu', input_shape=(time_steps, total_atributos), return_sequences=True),
        Dropout(0.2),
        LSTM(64, activation='relu'),
        Dropout(0.2),
        Dense(NUM_DEZENAS, activation='sigmoid')  # 25 saídas (probabilidade de cada dezena)
    ])

    # 2.4. Compilação
    modelo.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',  # Adequado para classificação multi-rótulo
        metrics=['accuracy']
    )

    # 2.5. Treinamento
    print("INFO: Iniciando treinamento do modelo...")
    # Usando batch_size fixo de 32, mas o lote original era 15. Mantendo 32 por ser mais comum.
    modelo.fit(
        x_treino, y_treino,
        epochs=periodo,
        batch_size=32,
        validation_data=(x_teste, y_teste),
        verbose=1
    )
    print("INFO: Treinamento concluído.")

    # 2.6. Avaliação
    perda, acuracia = modelo.evaluate(x_teste, y_teste, verbose=0)
    print(f"INFO: Modelo avaliado. Acurácia no Teste: {acuracia:.4f}")

    # 2.7. Salvar o modelo
    os.makedirs(os.path.dirname(MODELO_PATH), exist_ok=True)
    modelo.save(MODELO_PATH)
    print(f"INFO: Modelo salvo em {MODELO_PATH}")

    return modelo, acuracia


def prever_proximo_sorteio(modelo: Sequential, base_dados: pd.DataFrame, time_steps: int = 5) -> List[float]:
    """
    Usa o modelo treinado para prever as probabilidades do próximo sorteio.

    Args:
        modelo: O modelo Keras/TensorFlow treinado.
        base_dados: DataFrame com os dados históricos (necessário para a última sequência).
        time_steps: Número de concursos anteriores a considerar.

    Returns:
        Uma lista de 25 floats, representando a probabilidade de cada dezena ser sorteada.
    """

    # 1. Preparar a última sequência de dados
    x, _ = engenharia_de_features(base_dados)

    # A última linha de X é a sequência de features para o próximo concurso
    ultima_sequencia = x.iloc[-time_steps:].values

    # Redimensionar para o formato de entrada do LSTM (1, time_steps, total_atributos)
    ultima_sequencia = np.expand_dims(ultima_sequencia, axis=0)

    # 2. Previsão
    probabilidades = modelo.predict(ultima_sequencia)[0]

    return probabilidades.tolist()