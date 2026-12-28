#!/usr/bin/env bash
# Запуск из каталога проекта: bash training/train_kaggle.sh
# Снова ждать версию 3 или забрать её файлы: bash training/train_kaggle.sh --collect 3
set -euo pipefail

: "${KAGGLE_API_TOKEN:?Задайте KAGGLE_API_TOKEN в окружении терминала}"
if ! command -v kaggle >/dev/null || ! command -v python3 >/dev/null; then
    echo "Нужны Python 3 и Kaggle CLI версии 2.2.5 или новее." >&2
    exit 1
fi
cli_version=$(kaggle --version)
if [[ $cli_version =~ ([0-9]+)\.([0-9]+)\.([0-9]+) ]]; then
    major=${BASH_REMATCH[1]}
    minor=${BASH_REMATCH[2]}
    patch=${BASH_REMATCH[3]}
    if (( major < 2 || (major == 2 && (minor < 2 || (minor == 2 && patch < 5))) )); then
        echo "Для работы с конкретной версией ноутбука нужен Kaggle CLI ≥ 2.2.5." >&2
        exit 1
    fi
fi

version=""
required=(best_model.pt metrics.json results.csv)
if (( $# == 2 )) && [[ $1 == --collect && $2 =~ ^[1-9][0-9]*$ ]]; then
    version=$2
elif (( $# != 0 )); then
    echo "Использование: bash training/train_kaggle.sh [--collect НОМЕР_ВЕРСИИ]" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT

# CLI определит владельца по токену. В папке отправки будут только два файла.
kaggle kernels init -p "$stage" >/dev/null
kernel=$(python3 - "$stage/kernel-metadata.json" <<'PY'
import json
import os
import sys
from pathlib import Path

path = Path(sys.argv[1])
metadata = json.loads(path.read_text(encoding="utf-8"))
owner = metadata["id"].split("/")[0]
dataset = os.getenv("KAGGLE_SCD_DATASET")
metadata.update(
    id=f"{owner}/yoloe26s-boxes-640",
    title="YOLOE26s Boxes 640",
    code_file="yoloe26s_boxes.ipynb",
    kernel_type="notebook",
    language="python",
    is_private=True,
    enable_gpu=True,
    enable_tpu=False,
    enable_internet=True,
    machine_shape="NvidiaTeslaT4",
    dataset_sources=[dataset] if dataset else [],
)
path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
print(metadata["id"])
PY
)

if [[ -z $version ]]; then
    required+=(learning_curves.png epoch_comparison.csv table_predictions.csv args.yaml)
    required+=(last_resume.pt best_single_model.pt checkpoint_comparison.csv)
    required+=(epoch_001.pt epoch_001.csv dataset.json artifacts.csv)
    cp -- "$root/yoloe26s_boxes.ipynb" "$stage/"
    pushed=$(kaggle kernels push -p "$stage" --accelerator NvidiaTeslaT4)
    echo "$pushed"
    if [[ $pushed =~ Kernel\ version\ ([0-9]+)\ successfully\ pushed ]]; then
        version=${BASH_REMATCH[1]}
    else
        echo "Номер версии неизвестен. Проверьте Kaggle перед повторным запуском." >&2
        exit 1
    fi
fi

# Все запросы привязаны к одной версии, даже если параллельно стартует другая.
ref="$kernel/$version"
dest="$root/outputs/$ref"
mkdir -p -- "$dest"
echo "Вернуться к этому запуску можно командой bash training/train_kaggle.sh --collect $version"

failures=0
while true; do
    if ! status=$(kaggle kernels status "$ref"); then
        failures=$((failures + 1))
        if (( failures >= 5 )); then
            echo "Не удалось получить статус $ref. Обучение не отменялось." >&2
            exit 1
        fi
        sleep 30
        continue
    fi
    failures=0
    echo "$(date '+%F %T')  $status"
    state=${status##*has status }
    state=${state%%$'\n'*}
    case "${state^^}" in
        *COMPLETE*|*SUCCESS*) break ;;
        *ERROR*|*FAIL*|*CANCEL*|*TIMEOUT*|*ABORT*|*STOP*)
            kaggle kernels logs "$ref" > "$dest/kaggle.log" || true
            kaggle kernels output "$ref" -p "$dest" || true
            echo "Kaggle остановил запуск. Доступные файлы сохранены в $dest" >&2
            exit 1
            ;;
        *QUEUED*|*RUNNING*|*PENDING*|*STARTING*|*PREPARING*|*INITIALIZING*) sleep 60 ;;
        *)
            echo "Неизвестный статус Kaggle для $ref." >&2
            exit 1
            ;;
    esac
done

# После завершения Kaggle может ещё публиковать выходные файлы.
for delay in 0 15 30 60 120; do
    sleep "$delay"
    if ! kaggle kernels output "$ref" -p "$dest" --page-size 100; then
        continue
    fi
    missing=()
    for file in "${required[@]}"; do
        [[ -s "$dest/$file" ]] || missing+=("$file")
    done
    # У старых коротких прогонов нет списка файлов.
    if [[ -s "$dest/artifacts.csv" ]]; then
        while IFS=, read -r file bytes; do
            [[ $file == file ]] && continue
            bytes=${bytes%$'\r'}
            if [[ $file == */* || ! $bytes =~ ^[0-9]+$ ]]; then
                echo "Некорректная запись в artifacts.csv" >&2
                exit 1
            fi
            if [[ ! -f "$dest/$file" || $(stat -c %s -- "$dest/$file") != "$bytes" ]]; then
                missing+=("$file")
            fi
        done < "$dest/artifacts.csv"
    fi
    if (( ${#missing[@]} )); then
        echo "Ожидаем файлы ${missing[*]}"
        continue
    fi

    echo "Веса и отчёт сохранены в $dest"
    if [[ -s "$dest/learning_curves.png" ]]; then
        echo "Графики по эпохам — $dest/learning_curves.png"
    fi
    cat "$dest/metrics.json"
    exit 0
done

echo "Получены не все файлы. Повторите bash training/train_kaggle.sh --collect $version" >&2
exit 1
