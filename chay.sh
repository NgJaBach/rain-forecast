#!/usr/bin/env sh
# Khởi chạy bản demo dự báo mưa trên Linux.
#   ./chay.sh             chỉ máy này truy cập được (http://127.0.0.1:8000/)
#   ./chay.sh --lan       mở cho mọi thiết bị trong cùng mạng (host 0.0.0.0)
#   ./chay.sh --offline   không gọi mạng, dùng bộ nhớ đệm và data/sample_live.json
# Lần đầu: tạo .venv, cài requirements.txt và huấn luyện models/bundle.joblib ngay trên máy này.
set -eu

cd "$(dirname "$0")"

LAN=0
OFFLINE=0
PORT=8000
while [ $# -gt 0 ]; do
    case "$1" in
        --lan) LAN=1 ;;
        --offline) OFFLINE=1 ;;
        --port) shift; PORT="$1" ;;
        -h|--help)
            sed -n '2,6p' "$0"
            exit 0 ;;
        *) echo "Tham số không hợp lệ: $1 (chỉ nhận --lan, --offline, --port SỐ)"; exit 2 ;;
    esac
    shift
done

PY_SYS="${PYTHON:-python3}"
if ! command -v "$PY_SYS" >/dev/null 2>&1; then
    echo "Không tìm thấy $PY_SYS. Hãy cài Python 3.10 trở lên."
    exit 1
fi

if [ ! -x .venv/bin/python ] || ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
    echo "Tạo môi trường ảo .venv ..."
    rm -rf .venv
    if ! "$PY_SYS" -m venv .venv; then
        rm -rf .venv
        echo "Không tạo được môi trường ảo. Trên Ubuntu hoặc Debian, cài gói python3-venv rồi chạy lại:"
        echo "    sudo apt install python3-venv"
        exit 1
    fi
fi
PY=.venv/bin/python

echo "Cài thư viện từ requirements.txt ..."
"$PY" -m pip install --disable-pip-version-check -q -r requirements.txt

if [ ! -f models/bundle.joblib ]; then
    echo "Chưa có models/bundle.joblib: huấn luyện trên máy này (lần đầu, có thể mất vài phút) ..."
    mkdir -p models
    "$PY" train_bundle.py --data data --out models/bundle.joblib
fi

set -- --bundle models/bundle.joblib --port "$PORT"
if [ "$LAN" -eq 1 ]; then
    set -- "$@" --lan
    echo "CẢNH BÁO: chế độ --lan mở máy chủ cho mọi thiết bị trong cùng mạng."
fi
if [ "$OFFLINE" -eq 1 ]; then
    set -- "$@" --offline
fi

echo "Địa chỉ trên máy này: http://127.0.0.1:$PORT/  (Ctrl+C để dừng)"
exec "$PY" -m raincast.server "$@"
