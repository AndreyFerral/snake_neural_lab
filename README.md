# Snake Neural Lab

Локальная лаборатория обучения с подкреплением (Reinforcement Learning) для игры «Змейка» с живой веб-визуализацией процесса обучения, графа нейросети и диагностикой качества на полях от `10×10` до `35×35`.

<p align="center">
  <img src="docs/assets/ppo-victory-10x10.gif" alt="PPO 10x10 полная победа 97/97" width="420" />
  <br />
  <sub><b>PPO (Map)</b> — полная победа <b>97/97</b> на карте <code>10×10</code> (чистая 1-step политика без lookahead и циклов Гамильтона)</sub>
</p>

## Интерфейс

### Главный экран
Игровое поле, выбор агента и размера карты (`10×10`–`35×35`), поповеры **Веса** (создание/клонирование/переименование/удаление `.pt` и per-file переключатель **Мульти-поле**) и **Модель** (для `.h5`), 5 режимов скорости (`Разбор` → `Турбо`), live-вероятности действий и оценка состояния `V(s)`, кнопка **Тест (20)** с полосой сохранённого результата и номером эпизода, статистика исходов и текущие награды/штрафы.

![Главный экран — PPO (Map)](docs/assets/ui-main.png)

### Нейросеть и аналитика
Живой граф активных связей (`48` входных сигналов → `96` (Fusion + MinGRU) → `48` → политика), эгоцентрическая локальная карта `19×19` (`6` каналов) глазами змейки и графики истории обучения.

![Нейросеть и аналитика — PPO (Map)](docs/assets/ui-network.png)

## Быстрый старт

### Требования и установка
- Python 3.12 (`venv/` в корне проекта)
- Основные пакеты: `torch` (CPU), `numpy`, `numba` (и опционально `orjson`; список — в `requirements.txt`)
- Опционально для инференса `.h5` моделей `Zmey-smart`: `tensorflow` / `h5py`
- Опционально для оффлайн GPU-бенчмарков на AMD (Windows): `venv_rocm/` (см. команду переустановки в `AGENTS.md`)

Быстрая установка после `git clone`:
```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Запуск веб-интерфейса
- Двойной клик по **`start_web.bat`** — переносимый запуск для Windows (автоматически создаёт/обновляет ярлык **`Запустить Snake Web.lnk`** с иконкой в корне проекта и игнорирует его в Git через `*.lnk`).
- Либо из PowerShell:
```powershell
.\start_web.ps1
```
- Либо напрямую через модуль Python:
```powershell
.\venv\Scripts\python.exe -m snake_lab --host 127.0.0.1 --port 8000
```
После запуска откройте в браузере `http://127.0.0.1:8000`.

## Агенты и режимы

| Агент | Архитектура | Входы | Обучение |
|---|---|---|---|
| **PPO (Map)** | `PPORecurrentResNet` — Actor-Critic (`ResNet CNN 20→32` + `LayerNorm/SiLU` + residual `MinGRU 96` + split MLP `96→48`, `86 264` пар.) | `19×19` эго-карта (`6` каналов) + `48` сигналов (схема `A1b_comp_full`) | `32` параллельные среды, per-file **Мульти-поле**, Failure-Replay, Polish-фаза, EMA, Anti-Drift |
| **DQN** | Dueling Double DQN (`QNetwork`, MLP `64→32`, `~4.5k` пар.) | `34` относительных сигнала | Prioritized Experience Replay + N-step |
| **Zmey-smart** | Внешняя Keras-модель (`.h5` из `.runtime/`) | Внутренние признаки модели | Только режим «ИИ» (инференс) с выбором файла модели |

### Ключевые возможности PPO
- **Мульти-поле (per-file)**: настраивается отдельно для каждого файла весов в поповере **Веса**; `32` фоновые среды обучаются на взвешенном миксе с упором на выбранную карту и якорем `10×10` (`10×10`: `16×10 + 8×15 + 8×20`, `15×15`: `16×15 + 10×10 + 6×20`, `20×20`: `14×20 + 12×10 + 6×15`). Это одновременно ускоряет рост на больших полях и повышает точность на базовой `10×10`.
- **Управление файлами весов**: создание с нуля, клонирование текущих весов, переименование и удаление `.pt`-файлов прямо в UI с изолированной статистикой, рекордами и режимом «Мульти / 1 карта» для каждого файла; состояние обучения (`updates`, рекорды заполненности) читается напрямую из `.pt`-чекпоинта и не сбивается при подмене или переключении файлов.
- **Чистая 1-step политика**: без lookahead, перебора дерева и предрасчитанных циклов Гамильтона — локальное окно `19×19` (`6` каналов) и память `MinGRU 96` переносятся на любые размеры карт `10×10`…`35×35` (после полного цикла `~8 500` апдейтов с `polish_mode` ориентиры на независимом прогоне: `10×10` ~`95–98%`, `15×15` ~`87–92%`, `20×20` ~`90–92%`, zero-shot `25×25` ~`87–93%`, `30×30` ~`75%`).
- **Ускорение на CPU и оффлайн GPU**: параллельное BFS-ядро на `numba` (`@njit(cache=True, nogil=True, parallel=True)` с `prange`), свёртки в `channels_last` (`NHWC`), предвыделенные rollout-буферы, ленивый `AdamW`, фоновый прогрев при старте и CUDA/HIP Graph при оффлайн-прогонах на GPU (`venv_rocm`).
- **Тест (20)**: честная greedy-оценка текущей сети прямо из UI без влияния на обучение; результат и эпизод модели сохраняются для сравнения весов, а устаревшие оценки автоматически очищаются при перезапуске или смене весов.

## Структура проекта

### Запуск и зависимости
- **`start_web.bat`**, **`start_web.ps1`** — переносимый запуск веб-сервера и UI (при старте создаёт локальный `.lnk`-ярлык в корне) или `python -m snake_lab`.
- **`requirements.txt`** — минимальные Python-зависимости проекта.

### Ядро, агенты и бэкенд (`snake_lab/`)
- **`snake_lab/config.py`** — единая конфигурация: размеры карт (`10`–`35`), метки сигналов (`34` для DQN, `48` для PPO по схеме `A1b_comp_full` из пула `74` признаков), `5` пресетов скорости (`1..5`), награды/штрафы, гиперпараметры сетей.
- **`snake_lab/bfs_numba.py`** — Numba JIT-ядро BFS (`34` базовых сигнала + полный пул PPO-признаков + эго-карта `19×19×6` за один проход, с поддержкой `prange` по батчу).
- **`snake_lab/env.py`** — игровая среда `SnakeEnv`: физика змейки, кэш наблюдений, сериализация состояния.
- **`snake_lab/networks.py`** — нейросети PyTorch (`QNetwork` для Dueling DQN, `PPORecurrentResNet` для PPO Gen-2 на `MinGRU`, `PPOMapNetwork` для совместимости).
- **`snake_lab/ppo.py`** — `PPOAgent`, `ParallelPPORunner` (`32` среды, single/multi-board, Failure-Replay, Polish-фаза, EMA, Anti-Drift, температурный выход из голодных петель).
- **`snake_lab/dqn.py`** — `DQNAgent`, `PrioritizedReplayBuffer` (SumTree) и общие хелперы оценки рисков.
- **`snake_lab/smart.py`** — обёртка для инференса `.h5`-моделей `Zmey-smart`.
- **`snake_lab/backend.py`** — состояние симуляции, CRUD/переименование файлов весов `.pt`, per-file мульти-поле, фоновый воркер PPO, greedy-оценка и потокобезопасное автосохранение.
- **`snake_lab/api.py`** — HTTP-сервер, REST API (`/api/state`, `/api/frame`, `/api/command`, `/api/debug_log`, `/api/health`) и SSE-поток `/api/frame_stream`.
- **`snake_lab/telemetry.py`** — упаковка статистики решений, связей графа сети и правил наград под активного агента.
- **`snake_lab/storage.py`** — атомарное сохранение JSON-статистики и логирование производительности.

### Фронтенд (`frontend/`)
- **`frontend/index.html`**, **`frontend/styles.css`**, **`frontend/config.js`**, **`frontend/renderers.js`**, **`frontend/app.js`**, **`frontend/snake.ico`** — интерфейс приложения (поповеры «Веса»/«Модель», `5` режимов скорости, граф сети, эго-карта `19×19`, графики, «Итог игры», SSE-синхронизация с паузой на фоновой вкладке).

### Тесты, стенды оценки и медиа-инструменты (`tests/`, `tools/`)
- **`tests/test_snake_env.py`**, **`tests/test_agents.py`**, **`tests/test_web_backend.py`** — юнит-тесты среды, агентов, мульти-поля, CRUD весов и HTTP/SSE API.
- **`tests/eval_ppo.py`**, **`tests/eval_dqn.py`** — консольные стенды честной оценки и классификации причин смертей на любых картах.
- **`tools/capture_media.py`** — универсальный CLI-инструмент записи GIF-реплеев на любых картах (`10×10..100×100+`, режимы `gif` и `suite`) и автосъёмки актуальных UI-скриншотов (`screenshots` через Playwright в изолированном сервере).

### Рабочие данные (`.runtime/`)
- `snake_ppo*.pt`, `snake_dqn*.pt` — чекпоинты весов и оптимизаторов.
- `*.h5` — модели `Zmey-smart`.
- `snake_model_stats.json` — история эпизодов, графики, рекорды и последний `Тест (20)` по файлам весов и картам.
- `active_context.json` — последние настройки интерфейса.

## Проверка и оценка моделей

Запуск юнит-тестов:
```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -v
```

Консольная оценка PPO (например, `100` игр на `10×10`, `25` на `15×15` или набор карт `multiboard`):
```powershell
.\venv\Scripts\python.exe tests\eval_ppo.py eval --board-size 10 --episodes 100
.\venv\Scripts\python.exe tests\eval_ppo.py eval --board-size 15 --episodes 25
.\venv\Scripts\python.exe tests\eval_ppo.py multiboard --boards 10,15,20
```

Запись GIF-реплеев (`10×10..100×100+`) и обновление UI-скриншотов:
```powershell
.\venv\Scripts\python.exe tools\capture_media.py gif --board-size 10 --attempts 5 --require-victory --out docs\assets\ppo-victory-10x10.gif
.\venv\Scripts\python.exe tools\capture_media.py suite --boards 10,15,20,25,35,50,100 --out-dir .runtime\media_showcase
.\venv\Scripts\python.exe tools\capture_media.py screenshots --out-dir docs\assets
```
