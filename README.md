# NonSlop

Сервис находит измененные области изображения и определяет способ правки:
`ps`, `flux1dev`, `flux1filldev` или `non-ai`. Показывает наложение и позволяет
скачать PNG-маску. Принимает JPEG, PNG и WebP до 20 МиБ.

## Просмотр результата

- Большое рабочее поле, увеличение колесом или кнопками, перемещение перетаскиванием.
  Клавиатура: `+` / `-`, стрелки; `0` вписывает изображение.
- «Показать все находки» приближает общий охват маски; список областей позволяет
  рассмотреть отдельные компоненты. При более чем 50 компонентах список ограничен
  крупнейшими, но скачанная маска и общий охват сохраняют **все** пиксели.
- Цвет маски переключается: фуксия, бирюзовый, жёлтый. Есть прозрачность заливки
  и режим контура; тёмная внешняя обводка повышает контраст. Это только визуализация.
- Жёлтая пунктирная рамка обозначает ROI дополнительного прохода B, а не подделку.
  Её можно скрыть; весь кадр до этого анализирует A.
- Локализация и предположение классификатора показаны отдельно. `non-ai` не удаляет
  непустую маску: интерфейс сообщает о расхождении. Пустой вход классификатора
  означает недоступную атрибуцию, а не подтверждённую подлинность.
  При пустой маске интерфейс и PDF поясняют, что способ изменения не определяется,
  поскольку модель не выделила подозрительных областей; оценки классов не показываются.
- «Скачать PDF-отчёт» создаёт автономный PDF с исходником, наложением, пояснениями
  и метаданными модели. Отчёт формируется в браузере; PNG-маска скачивается отдельно.
- Кнопки «До правки» и «После правки» отправляют реальные изображения в API. Это пара одной сцены из TRAIN,
  явно обозначенная как демонстрация интерфейса, а не независимый тест качества.
  Происхождение: `services/web/frontend/examples/README.md`.

API: `manipulated` теперь означает непустую сегментацию независимо от атрибуции;
добавлены `attribution_status`, `regions`, `region_count`, `findings_bounds` и
`regions_truncated`. Модель, пороги и пиксели маски не менялись. Старое поле
`overlay_base64` сохранено для совместимости; новый интерфейс рисует цветную маску сам.

Интерфейс поддерживает очередь: `POST /api/analyze` возвращает `202` и `job_id`,
затем статус читается из `GET /api/jobs/{job_id}`. Позиция в очереди видна пользователю.
Синхронный ответ старого worker также поддерживается. В актуальном worker файл временно
сохраняется для обработки, а готовый результат хранится до 5 минут; это не постоянная история.

## Как работает

```text
Браузер -> web (nginx) -> api (FastAPI) -> inference (PyTorch)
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

## Проверка и остановка

Тесты (после подготовки кода модели и установки зависимостей):

```bash
python -m pip install pytest
PYTHONPATH=services/inference/model_code python -m pytest -q
node --test services/web/tests/frontend-flow.test.cjs
```

Node.js >= 20 нужен только для тестов интерфейса; браузеру сборщик не требуется.
Тесты используют подставные модели, поэтому отдельно проверяйте реальный инференс.

```bash
curl http://localhost:8080/api/health
docker compose logs -f
docker compose down
```

`device` в ответе health показывает выбранное устройство. Перед сменой режима
остановите текущий Docker-стек. Для CUDA/MPS добавляйте к командам Compose те же
`-f`, что при запуске; нативный MPS-worker останавливается через Ctrl+C.
