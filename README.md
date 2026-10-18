# SlopTrace

Демо системы поиска локальных ИИ-изменений на изображениях. Загрузите JPEG, PNG
или WebP: сервис покажет результат, наложение найденной области и бинарную маску
исходного размера. Маску можно скачать как одноканальный PNG со значениями 0/255.
Поддерживаются статичные изображения до 20 МиБ и 16 мегапикселей.
Анализ начинается автоматически после выбора или перетаскивания файла.
«Очистить» возвращает окно загрузки и отменяет ожидание текущего результата.

Переключатель **Normal / Advanced** находится в шапке. Выбор сохраняется в
браузере между посещениями. При переключении режима уже загруженное изображение
проверяется заново; во время обработки переключатель недоступен.

- **Normal** — исходный конкурсный A448 + один нативный B384 ROI.
- **Advanced** — включает точный B-кроп, выбранный A в Normal, и покрывает весь
  кадр квадратами 384×384 с шагом 192 пикселя (перекрытие 50%). Совпадающие
  квадраты обрабатываются один раз. Вероятности усредняются с плавными
  косинусными весами: центр каждого кропа имеет больший вес, чем его края.
  Порог `0.65` применяется один раз после объединения всей карты. Бинарная
  маска Normal не вклеивается, поэтому её прямоугольная граница не переносится
  в результат. Крайние квадраты доходят до границ изображения; изображения
  меньше квадрата дополняются отражением и обрезаются до исходного размера.
  Смена контекста кропа может менять ответ модели, поэтому Advanced не обязан
  сохранять все пиксели Normal. Точность Advanced отдельно не валидирована.

В Advanced поверх размытого изображения показаны процент обработки и число
готовых фрагментов. Это фактический прогресс инференса; время загрузки файла
и подготовки результата показано отдельно. Очистка или закрытие вкладки
отменяет обработку после текущего фрагмента. Advanced выполняет больше проходов
и не является конкурсным режимом с ограничением 100 GFLOPs.

## Устройство

```text
Браузер → web (nginx, интерфейс) → api (FastAPI) → inference (FastAPI + PyTorch)
           localhost:8080          внутренняя сеть Docker
```

Три отдельных контейнера. API принимает загрузку и обращается к модели по HTTP;
inference держит обе модели A/B в памяти и выполняет одну проверку за раз. Повторный
запрос во время проверки получает понятный ответ о занятости. Публичный порт
привязан к localhost. Фотографии и результаты не сохраняются на сервере, БД нет.

Код и зависимости разделены по сервисам, Compose и общие настройки остаются в корне:

```text
pytest.ini
compose.yaml / compose.mps.yaml / compose.cuda.yaml
services/
  api/          app.py, requirements.txt, Dockerfile
  inference/    app.py, detector.py, prepare_model.py, requirements.txt, Dockerfile
    artifacts/  исходный ZIP модельного релиза
    models/     manifest.json, A.pth, B.pth
    model_code/ aic/ из проверенного модельного релиза
    tests/
  web/          Dockerfile, nginx.conf, frontend/, tests/
  common/       общий HTTP-код
```

Python-образы собираются в два этапа: pip устанавливает зависимости сервиса
в `/opt/venv`, затем готовое окружение копируется в чистый runtime-образ вместе
с кодом. Промежуточные установочные слои и кэш пакетов в runtime не переносятся.
API содержит только HTTP-зависимости; inference добавляет ML-пакеты.
В каждом Python-контейнере используется одно окружение с выбранным вариантом PyTorch.

Размер готового образа и место, занятое кэшем Docker-сборки, — разные величины.
Их можно посмотреть через `docker image ls` и `docker system df`; сохранённые
старые образы и build cache не входят в размер нового runtime-образа.

## Python и зависимости

Нужны Python 3.11 или 3.12. Запускайте команды из корня репозитория.
Для нативного запуска создайте окружение и установите минимальные зависимости API:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r services/api/requirements.txt
```

Для inference сначала выполните **одну** подходящую команду установки PyTorch.
CPU на Linux x86_64:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cpu
```

macOS на Apple Silicon и Linux arm64 используют обычные пакеты с PyPI;
на Apple Silicon они также поддерживают MPS:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1
```

CUDA 12.4 на Linux x86_64:

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu124
```

Затем установите остальные зависимости inference:

```bash
python -m pip install -r services/inference/requirements.txt
```

`services/inference/requirements.txt` включает API-зависимости через
`-r ../api/requirements.txt`. Версии приложений зафиксированы в этих двух
файлах, вариант PyTorch выбирается командой выше. В Docker соответствующий
вариант устанавливается автоматически.

## Подготовка модели

Нужны Python 3.11 или 3.12, архив исходников `roi_soup_sel_source.zip` и оба
чекпоинта выбранного релиза: `A.pth` и `B.pth`. Файлы передаются отдельно от исходников
интерфейса; ссылки на них нужно приложить при сдаче. Сервис ничего не скачивает
при запуске и не обучает модель. Запускайте команды из корня этого репозитория.

В этом рабочем окружении файлы скачаны с `hse-hpc` в каталог сервиса:

```bash
python -m services.inference.prepare_model \
  services/inference/artifacts/roi_soup_sel_source.zip \
  services/inference/models/A.pth \
  services/inference/models/B.pth
```

На другой машине замените три аргумента путями к скачанным файлам **этого же
релиза**. Скрипт сверяет SHA256 и размер с `services/inference/models/manifest.json`, извлекает
неизменённые файлы инференса в `services/inference/model_code/aic` и копирует
веса в `services/inference/models/A.pth` и `services/inference/models/B.pth`.
Файлы с другими контрольными суммами не принимаются. Веса, исходный ZIP и `services/inference/model_code`
исключены из Git и ZIP интерфейса. Подготовьте модель перед запуском inference.

## Docker: CPU, Linux и Mac

Нужны Docker Engine с Compose либо Docker Desktop. Для всех вариантов используйте
Compose **2.30 или новее** (`gpus` в CUDA-варианте требует этой версии;
[документация Docker](https://docs.docker.com/reference/compose-file/services/#gpus)).
Первичная сборка скачивает образы и зависимости;
подготовленный сервис работает без доступа к сети за пределами Docker.
На Mac разрешите Docker Desktop достаточно памяти для PyTorch и модели
(практический ориентир: 8 ГБ).

```bash
docker compose up --build -d
docker compose ps
curl http://localhost:8080/api/health
```

Откройте [localhost:8080](http://localhost:8080). При первом запуске дождитесь
загрузки модели; `web` и `api` стартуют после готовности inference. CPU-сборка
поддерживает amd64 и arm64 без эмуляции; Docker на Mac использует **CPU**.

```bash
docker compose logs -f inference
docker compose down
```

Оба весовых файла монтируются только для чтения; в Docker-образы они не включаются.
При замене утверждённого модельного релиза нужно обновить manifest и проверки
адаптера `services/inference/detector.py`, подготовить его файлы и пересобрать образ inference.

## Docker: NVIDIA CUDA

Нужны Linux x86_64, совместимый драйвер NVIDIA и настроенный NVIDIA Container Toolkit.
CUDA-образ использует PyTorch 2.5.1 / CUDA 12.4; Compose выдаёт контейнеру GPU.
Версии согласованы с [официальной инструкцией PyTorch](https://pytorch.org/get-started/previous-versions/#v251).

```bash
docker compose -f compose.yaml -f compose.cuda.yaml up --build -d
curl http://localhost:8080/api/health
```

В ответе `device` должен быть `cuda`. Если CUDA недоступна, worker завершится с
ошибкой вместо незаметного перехода на CPU. Остановка:

```bash
docker compose -f compose.yaml -f compose.cuda.yaml down
```

## Mac с Apple Silicon: MPS на GPU

Docker Desktop запускает Linux-контейнеры и не передаёт им Metal/MPS
([поддержка GPU в Docker Desktop](https://docs.docker.com/desktop/features/gpu/)). Поэтому
на Mac с поддержкой MPS inference запускается **нативно в macOS**, а интерфейс
и API могут оставаться в Docker. Для этого варианта нужны macOS 12.3+,
Apple Silicon и arm64 Python. Для остальных Mac используйте CPU в Docker.
Проверка доступности соответствует [документации MPS для PyTorch 2.5.1](https://github.com/pytorch/pytorch/blob/v2.5.1/docs/source/notes/mps.rst).

После подготовки модели установите нативные зависимости macOS:

```bash
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1
python -m pip install -r services/inference/requirements.txt
python -c 'import torch; print("MPS:", torch.backends.mps.is_available())'
```

Сначала остановите предыдущий Docker-вариант через соответствующую команду
`down`, если он работает. В первом терминале:

```bash
PYTHONPATH=services/inference/model_code DEVICE=mps \
  MODEL_PATH=services/inference/models/A.pth \
  .venv/bin/python -m uvicorn services.inference.app:app --host 127.0.0.1 --port 8001
```

Во втором терминале:

```bash
docker compose -f compose.yaml -f compose.mps.yaml up --build -d
curl http://localhost:8080/api/health
```

Проверьте `device: mps` в ответе. Контейнер API обращается к macOS через
`host.docker.internal:8001`; контейнер inference отключён профилем. Worker слушает только localhost. Остановка Docker-части:

```bash
docker compose -f compose.yaml -f compose.mps.yaml down
```

Нативный worker останавливается Ctrl+C. Чтобы полностью обойтись без Docker,
запустите worker с `--host 127.0.0.1`, а во втором терминале — gateway:

```bash
INFERENCE_URL=http://127.0.0.1:8001 \
  .venv/bin/python -m uvicorn services.api.app:app --host 127.0.0.1 --port 8000
```

Тогда интерфейс доступен на [localhost:8000](http://localhost:8000). Для
нативного CPU поменяйте `DEVICE=mps` на `DEVICE=cpu`; `DEVICE=auto` выбирает
CUDA, затем MPS, затем CPU. Если явно выбранный ускоритель недоступен, запуск
завершится с понятной ошибкой.

## Какая модель используется

В демо подключён релиз **`roi_soup_sel_nogate`** — тот же A/B-пайплайн, который
использован для `roi_soup_sel_nogate.zip`. Каждый чекпоинт содержит усреднённые
SOUP-веса. Модель A обрабатывает полный кадр в `448×448`, затем по массе
вероятности выбирается область исходного изображения. Модель B уточняет её
в `384×384`, и результат заменяет соответствующую область предсказания A.
Порог внутри области — `0.65`, снаружи — `0.55`; обнуление маски по голове
классификации отключено (`nogate`). Подбора порогов в интерфейсе нет.
Если хотя бы одна сторона изображения меньше 384 пикселей, нативный кроп не
помещается: используется предсказание A с порогом `0.55`.

SHA256 весов:

- A: `59a95cf2e297cba62fd9ecede304c1c6fafee578e7a1bc27ac3a20efa2895300`.
- B: `11fdbf83071234897bac924a66d8dcb6f0b98022f4c7df9a19d7265392f76e7b`.

Полные сведения и контрольные суммы — в `services/inference/models/manifest.json`.
Зафиксированный AIC на выделенной train-валидации: **0.9151**; это не метрика
пользовательских изображений. Вычислительная сложность пайплайна составляет
**95.1305 GFLOPs**. Ограничение **50 мс на H100 пока не подтверждено замером**.
Время в интерфейсе относится к текущей машине и не служит H100-бенчмарком.

CPU и MPS используют FP32, CUDA — FP16 по рецепту выбранного релиза.
Устройство и точность вычислений доступны в `/api/health`. Из-за различий
вычислений маски около порога могут отличаться. Совпадение конкурсного
submission проверяется отдельно на CUDA с кодом и настройками модельного
релиза; демо не заменяет эту проверку. Пустая предсказанная маска означает, что
модель не выделила изменение, и не гарантирует подлинность фотографии.

API принимает `POST /api/analyze` (Normal, JSON) или
`POST /api/analyze?mode=advanced` (поток `application/x-ndjson`). В потоке идут
события `progress` с полями `completed`, `total`, `percent`, затем `result` с
результатом либо `error` с описанием ошибки. При ошибке загрузки, неверном режиме
или занятости модели API возвращает обычный HTTP-код ошибки до начала потока.

## Проверки

После установки зависимостей inference добавьте pytest в локальное окружение:

```bash
source .venv/bin/activate
python -m pip install pytest==8.3.5
PYTHONPATH=services/inference/model_code python -m pytest -q
python -m pip check
```

Проверки сценариев интерфейса без дополнительных зависимостей (Node.js 20+):

```bash
node --test services/web/tests/frontend-flow.test.cjs
```

Проверка конфигураций развёртывания:

```bash
docker compose config --quiet
docker compose -f compose.yaml -f compose.mps.yaml config --quiet
docker compose -f compose.yaml -f compose.cuda.yaml config --quiet
```

После сборки проверьте `/api/health`, загрузку изображения, результат Normal,
прогресс Advanced и скачанную PNG-маску. Для сверки модельного поведения
используйте один и тот же разрешённый validation-пример и прежние веса.
Запуск на NVIDIA и H100-бенчмарк ещё требуют отдельной проверки.

## Материалы финальной сдачи

Сервис покрывает Docker-оформление и собственный интерфейс. Для оценки нужны
фактически загруженные материалы; наличие файлов в Git само по себе баллов не
даёт. По текущему условию за Docker и собственный интерфейс предусмотрено по
1 баллу. Ещё 1 балл требует записанного скринкаста с примерами. Дополнительный
функционал пока не реализуется по согласованному объёму задачи; соответствующий
1 балл остаётся за пределами этой версии.

К сдаче приложите ZIP исходников интерфейса, ссылку на точные веса, модельный
`source.zip` с инструкциями воспроизведения, итоговый `submission.zip` и
скринкаст/демо-видео. При замене финальной модели демо и конкурсный submission
должны использовать одни веса. Проверку H100 и финального submission выполняйте
по инструкциям модельного релиза.

Короткий план скринкаста (60–90 секунд):

1. Показать `docker compose ps`, открыть интерфейс и отметить устройство.
2. Загрузить разрешённое валидационное изображение с правкой, показать
   наложение, исходник и маску, скачать PNG.
3. Загрузить исходное валидационное изображение, показать ответ и пустую маску.
4. Кратко назвать модель и ограничения: это предсказание, возможны ошибки.

Для демонстрации используйте разрешённые train/validation-примеры или свои
изображения. Конкурсный test используется только для финального инференса.
Скринкаст ещё нужно записать.
