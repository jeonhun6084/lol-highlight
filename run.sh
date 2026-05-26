#!/bin/bash
# 롤 하이라이트 캐치 실행 스크립트

cd "$(dirname "$0")"

# Python 환경 확인
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3가 설치되어 있지 않습니다."
    exit 1
fi

# ffmpeg 확인
if ! command -v ffmpeg &> /dev/null; then
    echo "⚠️  ffmpeg가 설치되어 있지 않습니다."
    echo "   설치: brew install ffmpeg"
    echo ""
fi

# 의존성 설치 (처음 실행 시)
if ! python3 -c "import cv2; from PyQt6.QtWidgets import QApplication" &> /dev/null 2>&1; then
    echo "📦 패키지 설치 중..."
    pip3 install -r requirements.txt
    echo ""
fi

echo "⚡ 롤 하이라이트 캐치 시작..."
python3 main.py
