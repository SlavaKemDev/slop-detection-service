# Non Slop

Non Slop проверяет фотографии на ИИ-изменения, выделяет подозрительные области
и помогает определить вероятный способ обработки. Пользоваться сервисом можно
через сайт и Telegram-бота [@NonSlopBot](https://t.me/NonSlopBot).

Поддерживаются JPEG, PNG и WebP до 20 МиБ и 24 мегапикселей.

## Возможности

- Просмотр исходного изображения, выделенных изменений и маски.
- Увеличение изображения и переход к отдельным найденным областям.
- Настройка цвета и прозрачности выделения.
- Оценка вероятного источника изменений.
- Скачивание PDF-отчета и маски изменений в PNG.

## Как читать результат

- Меньше 1% возможных изменений - модель предполагает, что изображение настоящее.
- 1% и больше - модель предполагает ИИ-генерацию и оценивает источник изменений.
- Если сервис не уверен в источнике генерации, он укажет это в отчете.

## Подготовка к запуску

Нужен Docker с Compose >= 2.30. Все команды выполняются из корня репозитория.

Архив модели и файлы весов передаются отдельно. Разместите их по путям:

```text
services/inference/artifacts/roi_soup_r480x_fill_source.zip
services/inference/models/A.pth
services/inference/models/B.pth
services/inference/models/edit_source/best.joblib
```

Один раз выполните подготовку:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/app" -w /app \
  python:3.11-slim python -m services.inference.prepare_model \
  services/inference/artifacts/roi_soup_r480x_fill_source.zip \
  services/inference/models/A.pth services/inference/models/B.pth \
  --classifier services/inference/models/edit_source/best.joblib
```

### CPU: Linux и macOS

```bash
docker compose up --build -d
```

После загрузки моделей откройте [localhost:8080](http://localhost:8080)
и загрузите изображение для проверки.

### CUDA: NVIDIA

Нужны Linux x86_64, драйвер NVIDIA и NVIDIA Container Toolkit.

```bash
docker compose -f compose.yaml -f compose.cuda.yaml up --build -d
```

### MPS: Apple Silicon

На Mac запуск целиком в Docker использует CPU. Чтобы использовать MPS,
запустите обработчик отдельно в macOS, а сайт - через Docker.
Нужен Python 3.11 для arm64 и выполненная общая подготовка выше.

В первом терминале:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install torch==2.5.1 torchvision==0.20.1 -r services/inference/requirements.txt
PYTHONPATH=services/inference/model_code DEVICE=mps JOBS_DIR="$PWD/.jobs" \
  .venv/bin/python -m uvicorn services.inference.app:app --host 127.0.0.1 --port 8001
```

Оставьте этот терминал работающим. Во втором терминале:

```bash
docker compose -f compose.yaml -f compose.mps.yaml up --build -d
```

## Telegram-бот

Добавьте токен бота из [@BotFather](https://t.me/BotFather) в файл `.env`
по образцу `.env.example`:

```dotenv
BOT_TOKEN=ваш_токен
```

Для запуска сайта вместе с ботом используйте одну из команд:

```bash
# CPU
docker compose --profile telegram up --build -d

# CUDA
docker compose -f compose.yaml -f compose.cuda.yaml --profile telegram up --build -d

# MPS: сначала запустите обработчик в первом терминале, как описано выше
docker compose -f compose.yaml -f compose.mps.yaml --profile telegram up --build -d
```

Без профиля `telegram` запускается только сайт. Публичный адрес и дополнительные
порты для бота не нужны. С одним токеном должен работать один экземпляр бота;
если раньше использовался webhook, отключите его перед запуском.

В шапке сайта ссылка на Telegram появляется, когда бот успешно запущен.
Токен проверяется и username получается один раз при старте бота. Сайт читает
готовый username по внутреннему адресу контейнера; посещения сайта не вызывают
запросов к Telegram. При отсутствующем или невалидном токене ссылка скрыта.
После смены токена или username перезапустите бот. При отключении профиля
остановите ранее запущенный контейнер: `docker compose --profile telegram stop bot`.

### Как проверить изображение

В ЛС с [@NonSlopBot](https://t.me/NonSlopBot) просто отправьте фото или файл
JPEG, PNG, WebP без команды. В чатах ответьте на изображение командой
`/check@NonSlopBot`. Команда `/start` подскажет, как пользоваться ботом.

В любом чате можно отправить фото с `@NonSlopBot` в начале подписи или
ответить на фото сообщением, начинающимся с `@NonSlopBot`.
Также работает `/check` в подписи к изображению. Если изображения есть
в обоих сообщениях, бот проверит вложение в сообщении с вызовом.

Чтобы вызывать бота без добавления в чат, включите Guest Mode в настройках
бота в Mini App BotFather. После этого вызов через `@NonSlopBot` работает
и в чатах без добавленного бота.

Для сохранения качества отправляйте изображение как файл. Бот отвечает
отчетом с результатом проверки, площадью изменений и оценками источника.
В личном чате и группах с добавленным ботом отчет также содержит изображение
с наложенной маской и рамкой области детальной проверки. При вызове без
добавления бота в чат доступен текстовый отчет.
Пока ваша проверка не завершилась, дождитесь результата перед новой отправкой.

## Состояние, логи и остановка

```bash
docker compose ps
docker compose logs -f
docker compose down
```

Для CUDA и MPS добавляйте те же `-f`, что при запуске; если запускали бота,
добавляйте `--profile telegram`. Логи только бота:

```bash
docker compose --profile telegram logs -f bot
```

Перед сменой режима запуска остановите текущий сервис.
Обработчик MPS в отдельном терминале останавливается через Ctrl+C.

## Production: nonslop.chertan.me

На сервере репозиторий находится в `/home/ubuntu/non-slop`, ветка `main`.
Git работает от `ubuntu` через отдельный deploy key `non-slop`.
Нужны Python 3, `flock`, Docker Compose >= 2.30 и доступ `ubuntu` к
`sudo -n docker`. Перенесите четыре модельных файла из раздела подготовки
и создайте `.env` с `BOT_TOKEN`; эти файлы остаются вне Git.
Перед запуском остановите другие экземпляры бота с тем же токеном.

Первый запуск и последующие обновления выполняет один скрипт:

```bash
cd /home/ubuntu/non-slop
bash deploy/deploy.sh
```

Скрипт проверяет контрольные суммы моделей, собирает CPU-контейнеры и ждет
готовности сервисов до 240 секунд. Production-конфигурация публикует сайт
только на `127.0.0.1:8090`, ограничивает потоки вычислений и размер логов.
Для просмотра состояния используйте тот же Compose-проект:

```bash
sudo docker compose -p non-slop -f compose.yaml -f compose.production.yaml --profile telegram ps
```

Для автодеплоя установите systemd units:

```bash
sudo install -m 644 deploy/non-slop-deploy.service deploy/non-slop-deploy.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now non-slop-deploy.timer
journalctl -u non-slop-deploy.service -f
```

Таймер проверяет `origin/main` через 60 секунд после завершения предыдущей
проверки. Обновление допускается только при чистых отслеживаемых файлах
и возможности fast-forward. Успешный коммит записывается в
`/home/ubuntu/.local/state/non-slop/deployed-commit` после готовности сервисов.
При ошибке скрипт пытается запустить предыдущий успешный коммит, возвращает
checkout на `main` и повторяет попытку при следующем запуске таймера.
Первый деплой не имеет предыдущей версии для отката. Ошибка проверки
новых моделей требует передать соответствующие файлы вручную.
Перезапуск завершает текущие задания; незавершенные запросы надо отправить заново.

Рабочая конфигурация nginx находится в `/etc/nginx/sites-available/non-slop`
и подключена ссылкой из `sites-enabled/non-slop`. HTTP перенаправляется на
HTTPS, кроме `/.well-known/acme-challenge/`: для него используется
webroot `/var/www/letsencrypt`. HTTPS проксируется на `127.0.0.1:8090`.
HTTP-шаблон `deploy/nginx.conf` предназначен только для первичной настройки.

Сертификат выпущен через webroot без nginx-плагина:

```bash
sudo certbot certonly --webroot -w /var/www/letsencrypt --non-interactive --agree-tos --cert-name nonslop.chertan.me -d nonslop.chertan.me
curl --fail https://nonslop.chertan.me/api/health
```

Nginx использует `/etc/letsencrypt/live/nonslop.chertan.me/fullchain.pem`
и `privkey.pem`, TLS 1.2/1.3. Продление выполняет `certbot.timer`;
hook `/etc/letsencrypt/renewal-hooks/deploy/non-slop-nginx-reload`
проверяет конфигурацию и перезагружает nginx после обновления этого сертификата.
При обновлении приложения не заменяйте рабочую nginx-конфигурацию HTTP-шаблоном.
