# Atari Breakout DQN

Inteligencia Artificial que aprende a jogar uma versao didatica de **Atari Breakout** usando **Double Dueling Deep Q-Network (DQN)**.

O projeto foi feito em Python com `pygame` para o jogo e `torch` para a rede neural. A estetica e procedural: blocos, bola, paddle e HUD sao desenhados diretamente no Pygame, mantendo o visual pixelizado. O unico asset local e a fonte `Jersey 10`.

---

## O Que Está Implementado

Esta versao usa uma familia mais forte de DQN:

| Tecnica | Motivo |
|---|---|
| Replay Memory | Reaproveita experiencias antigas e quebra correlacao temporal |
| Target Network | Estabiliza os alvos de aprendizado |
| Double DQN | Reduz superestimacao dos Q-values |
| Dueling DQN | Separa valor do estado e vantagem de cada acao |
| Epsilon linear por steps | Explora por tempo controlado em vez de cair rapido demais |
| Avaliacao periodica | Mede performance sem exploracao, separada do treino |
| Avaliacao final maior | Usa mais episodios no fim para reduzir sorte estatistica |
| Baseline aleatorio | Permite comparar o DQN contra um jogador sem aprendizado |
| Logs CSV | Permite graficos e analise depois do treino |

O objetivo ainda e didatico: a IA recebe um estado vetorial, nao pixels crus da tela. Isso deixa o treino mais rapido e a explicacao mais clara.

---

## Como Funciona

O DQN aprende uma funcao chamada **Q(s, a)**:

- `s` e o estado atual do jogo.
- `a` e uma acao possivel.
- `Q(s, a)` estima o valor futuro de escolher aquela acao naquele estado.

Neste projeto, a IA escolhe entre tres acoes:

| Acao | Movimento |
|---|---|
| `0` | Parado |
| `1` | Esquerda |
| `2` | Direita |

Fluxo de treino:

```text
1. Observa o estado do jogo
2. Escolhe uma acao com epsilon-greedy
3. Recebe recompensa
4. Guarda a transicao no replay memory
5. Treina a rede com minibatches aleatorios
6. Atualiza a target network de tempos em tempos
7. Avalia o modelo sem exploracao a cada N episodios
```

---

## Estado da IA

Para manter o workshop leve e explicavel, o DQN nao aprende diretamente por pixels da tela. Ele recebe um vetor com informacoes do ambiente:

| Entrada | Descricao |
|---|---|
| `ball_x` | Posicao horizontal da bola |
| `ball_y` | Posicao vertical da bola |
| `ball_vx` | Velocidade horizontal da bola |
| `ball_vy` | Velocidade vertical da bola |
| `paddle_x` | Posicao horizontal do paddle |
| `dist_ball_paddle` | Distancia entre bola e paddle |
| `ball_down` | Indica se a bola esta descendo |
| `bricks_remaining` | Proporcao de blocos ainda ativos |
| `brick_flags` | Um valor `0/1` para cada bloco do tabuleiro |

---

## Recompensas

| Evento | Recompensa |
|---|---|
| Quebrar bloco | Positiva |
| Acertar o paddle | Positiva pequena |
| Limpar todos os blocos | Positiva grande |
| Perder a bola | Negativa |
| Passar o tempo | Penalidade pequena |

A pequena penalidade por tempo evita que a IA prefira apenas sobreviver sem quebrar blocos.

---

## Comecando em 5 Minutos

### 1. Ambiente Virtual

```bash
python -m venv venv
```

No Windows:

```bash
venv\Scripts\activate
```

No Mac/Linux:

```bash
source venv/bin/activate
```

### 2. Instalar Dependencias

```bash
pip install -r requirements.txt
```

### 3. Treinar a IA

Treino serio, sem renderizacao:

```bash
python src/main.py --mode train
```

Treino visual para demonstracao:

```bash
python src/main.py --mode train --render
```

Treino curto:

```bash
python src/main.py --mode train --episodes 50
```

Continuar a partir de um checkpoint ja salvo:

```bash
python src/main.py --mode train --resume models/best_dqn_20260521_140736.pth
```

---

## Medir Performance

Avaliar o checkpoint salvo:

```bash
python src/main.py --mode evaluate --episodes 20
```

Comparar contra uma politica aleatoria:

```bash
python src/main.py --mode random --episodes 20
```

Gerar graficos depois do treino:

```bash
python src/main.py --mode plot
```

Por padrao, o grafico e salvo com timestamp e quantidade de episodios:

```text
plots/20260521_143012_2544eps.png
```

Tambem e possivel escolher o nome:

```bash
python src/main.py --mode plot --plot-name experimento_epsilon_lento
```

Ou informar o caminho completo:

```bash
python src/main.py --mode plot --output plots/meu_grafico.png
```

Arquivos gerados:

| Caminho | Conteudo |
|---|---|
| `logs/training_metrics.csv` | Score, reward, epsilon, loss e medias de avaliacao |
| `logs/evaluation_scores.csv` | Score de cada episodio de avaliacao |
| `logs/random_baseline_scores.csv` | Scores do baseline aleatorio |
| `plots/<timestamp>_<eps>eps.png` | Curvas de treino, loss, epsilon e distribuicoes |
| `models/best_dqn_<timestamp>_epXXXX_evalYY_YY.pth` | Melhor checkpoint por score medio de avaliacao |
| `models/final_dqn_<timestamp>_epXXXX_stepNNN.pth` | Ultimo estado do treinamento |
| `models/manual_checkpoint_<timestamp>_epXXXX_stepNNN.pth` | Checkpoint salvo manualmente durante treino visual |

---

## Assistir o Modelo

Depois do treino:

```bash
python src/main.py --mode play
```

Ou informe um checkpoint especifico:

```bash
python src/main.py --mode play --model models/best_dqn_20260521_140736.pth
```

---

## Controles do Workshop

Durante o treino com renderizacao:

| Tecla | Acao |
|---|---|
| `UP` | Modo turbo |
| `DOWN` | Modo visual |
| `S` | Salvar checkpoint manual com timestamp |
| `ESC` | Fechar |

Durante treino sem renderizacao, use `Ctrl+C` no terminal para encerrar com seguranca. O bloco final do treino salva um checkpoint `final_dqn_<timestamp>_...pth` antes de sair.

Outra opcao e criar um arquivo chamado `STOP_TRAINING` na raiz do projeto. O treino detecta esse arquivo, remove ele e encerra salvando o checkpoint final.

---

## Estrutura do Projeto

```text
atari-breakout-dqn/
|-- assets/
|   `-- fonts/
|       `-- Jersey10-Regular.ttf
|-- config/
|   `-- config-dqn.ini
|-- src/
|   |-- main.py
|   |-- engine/
|   |   |-- config.py
|   |   |-- entities.py
|   |   `-- env.py
|   `-- ai/
|       `-- dqn/
|           |-- evaluator.py
|           |-- metrics.py
|           |-- network.py
|           |-- plots.py
|           |-- replay_memory.py
|           |-- trainer.py
|           `-- inference.py
|-- requirements.txt
`-- README.md
```

Durante o treino, as pastas `models/`, `logs/` e `plots/` sao criadas automaticamente.

---

## Configuracao

Os hiperparametros ficam em `config/config-dqn.ini`:

| Parametro | Descricao |
|---|---|
| `episodes` | Numero de episodios de treino |
| `max_steps_per_episode` | Limite de passos por episodio |
| `checkpoint_dir` | Pasta onde checkpoints sao salvos |
| `best_checkpoint_prefix` | Prefixo dos melhores checkpoints |
| `final_checkpoint_prefix` | Prefixo dos checkpoints finais |
| `manual_checkpoint_prefix` | Prefixo dos checkpoints manuais |
| `stop_file_path` | Arquivo usado para parar treino sem renderizacao |
| `learning_starts` | Quantos steps coletar antes de treinar |
| `gamma` | Peso da recompensa futura |
| `learning_rate` | Taxa de aprendizado da rede |
| `batch_size` | Tamanho dos lotes do replay memory |
| `memory_size` | Capacidade maxima do replay memory |
| `target_update_freq` | Frequencia de atualizacao da target network |
| `epsilon_decay_steps` | Steps para reduzir epsilon ate o minimo |
| `double_dqn` | Liga/desliga Double DQN |
| `dueling` | Liga/desliga arquitetura Dueling |
| `evaluate_every` | Frequencia de avaliacao |
| `final_episodes` | Numero de partidas da avaliacao final |
| `random_baseline_episodes` | Numero de partidas do baseline aleatorio |
| `plot_dir` | Pasta onde graficos padrao sao salvos |

---

## Visual

Paleta usada:

| Nome | Hex |
|---|---|
| `black` | `#1B181E` |
| `white` | `#FFFEFF` |
| `blue` | `#5784E6` |
| `dark_blue` | `#4B70C3` |
| `red` | `#CA423E` |
| `dark_red` | `#AB3934` |
| `yellow` | `#ECC444` |
| `dark_yellow` | `#C7A63A` |
| `green` | `#3B8449` |
| `dark_green` | `#326F3F` |

Os tijolos da primeira versao sao apenas retangulos normais. Variacoes visuais, como icones internos, hachuras e blocos especiais, podem ser adicionadas depois sem mudar a logica do DQN.

---

## Tecnologias

- **Python 3.10+**
- **Pygame**
- **PyTorch**
- **NumPy**
- **Matplotlib**
