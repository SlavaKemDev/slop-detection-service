# NonSlop

Сервис находит измененные области изображения и определяет способ правки:
`ps`, `flux1dev`, `flux1filldev` или `non-ai`. Показывает наложение и позволяет
скачать PNG-маску. Принимает JPEG, PNG и WebP до 20 МиБ.

## Как работает

```text
Браузер -> web (nginx) -> api (FastAPI) -> inference (PyTorch)
Telegram -> bot (aiogram) -> api -> inference
```

Модель A анализирует весь кадр в 448x448 и выбирает квадрат 384x384 для
уточнения моделью B. MobileNet объединяет маскированный ROI с признаками B
и определяет способ изменения. Веса загружаются один раз.
Релизы указаны в `services/inference/models/`.

## Подготовка

Нужен Docker с Compose >= 2.30. Команды выполняются из корня репозитория.
Архив исходников и три файла весов передаются отдельно. Разместите их по
путям из команды и один раз подготовьте модель через Docker:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/app" -w /app \
  python:3.11-slim python -m services.inference.prepare_model \
  services/inference/artifacts/roi_soup_sel_source.zip \
  services/inference/models/A.pth services/inference/models/B.pth \
  --classifier services/inference/models/edit_source/best.pth
```

Скрипт проверяет контрольные суммы и извлекает код модели.
Веса монтируются в контейнер только для чтения.

## CPU: Linux и macOS

```bash
docker compose up --build -d
```

Интерфейс: [localhost:8080](http://localhost:8080). Дождитесь загрузки моделей.

## CUDA: NVIDIA

Нужны Linux x86_64, драйвер NVIDIA и NVIDIA Container Toolkit.

```bash
docker compose -f compose.yaml -f compose.cuda.yaml up --build -d
```

## MPS: Apple Silicon

MPS недоступен внутри Linux-контейнеров Docker Desktop
([ограничение Docker](https://docs.docker.com/desktop/features/gpu/)).
Полностью Docker-запуск на Mac использует CPU. Для MPS доступен гибрид:
web и API в Docker, inference нативно в macOS.

Для MPS-worker нужен Python 3.11 (arm64). В первом терминале:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install torch==2.5.1 torchvision==0.20.1 -r services/inference/requirements.txt
PYTHONPATH=services/inference/model_code DEVICE=mps JOBS_DIR="$PWD/.jobs" \
  .venv/bin/python -m uvicorn services.inference.app:app --host 127.0.0.1 --port 8001
```

Во втором терминале:

```bash
docker compose -f compose.yaml -f compose.mps.yaml up --build -d
```

## Telegram: @NonSlopBot

Бот работает отдельным сервисом `bot` через long polling. Он обращается к тому
же API и использует те же модели, что и веб-интерфейс. Дополнительный порт
или публичный webhook не нужен. Без профиля `telegram` бот не запускается.

Добавьте `BOT_TOKEN` из BotFather в `.env` (см. `.env.example`). В Mini App
BotFather включите [Guest Mode](https://core.telegram.org/bots/features#guest-bots)
для @NonSlopBot. В чате, где бот не состоит,
ответьте на картинку сообщением `@NonSlopBot проверь на слоп` и отправьте его.
Это обычное сообщение с упоминанием; выбирать inline-результат не требуется.

Если бот уже добавлен в чат, ответьте на картинку командой `/check` или
`/check@NonSlopBot`. В личном чате с ботом команда работает так же.
В группах с включенным Privacy Mode используйте `/check@NonSlopBot`, чтобы
Telegram однозначно передал команду этому боту.
Поддерживаются фотографии и документы JPEG, PNG, WebP до 20 МиБ. Для сохранения
исходного качества отправляйте изображение как файл. Бот возвращает отчет
в формате Telegram Rich Messages: заголовок с результатом, долю измененной
области и таблицу оценок типов обработки по убыванию. Наиболее вероятный тип
выделен жирным. Проценты в таблице - оценки модели, а не доля изображения.
При пустой маске бот сообщает, что оценки типов не рассчитывались.
Отчет одинаково оформлен при `/check` и в Guest Mode.
Пока изображение пользователя ожидает в очереди inference или
обрабатывается, повторный запрос этого пользователя отклоняется, в том числе
из другого чата или через другой способ вызова. Проверки разных пользователей
идут в общую очередь inference. Ограничение учитывается в самой очереди и
сохраняется при перезапуске бота. Команда без картинки в reply показывает подсказку.

Запуск вместе с веб-интерфейсом:

```bash
# CPU
docker compose --profile telegram up --build -d
# CUDA
docker compose -f compose.yaml -f compose.cuda.yaml --profile telegram up --build -d
# MPS: сначала запустите нативный inference, как описано выше
docker compose -f compose.yaml -f compose.mps.yaml --profile telegram up --build -d
```

Держите только один экземпляр polling-бота с этим токеном. Если ранее был
настроен webhook, отключите его перед запуском polling. Логи бота:

```bash
docker compose --profile telegram logs -f bot
```

## Проверка и остановка

```bash
curl http://localhost:8080/api/health
docker compose logs -f
docker compose down
```

`device` в ответе health показывает выбранное устройство. Перед сменой режима
остановите текущий Docker-стек. Для CUDA/MPS добавляйте к командам Compose те же
`-f`, что при запуске; для бота добавляйте `--profile telegram`.
Нативный MPS-worker останавливается через Ctrl+C.
