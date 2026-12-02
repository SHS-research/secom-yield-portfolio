"""
LAM 9600 Metal Etch Data(MACHINE_Data.mat)를 Eigenvector Research 공식 페이지에서 받아 data/ 에 저장.
실행: python scripts/download_data.py        (이미 있으면 건너뜀, --force 로 다시 받기)
출처: https://eigenvector.com/data/Etch/index.html
인용: Wise, Gallagher, Butler, White, Barna, J. Chemometrics 13 (1999) 379-396.
      doi:10.1002/(SICI)1099-128X(199905/08)13:3/4<379::AID-CEM556>3.0.CO;2-N

이 파일은 저장소에 포함하지 않는다: 원 페이지에 재배포 조건이 명시되어 있지 않기 때문이다.
"""
import hashlib
import os
import sys
import urllib.request

URL = "https://eigenvector.com/data/Etch/MACHINE_Data.mat"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, "data", "MACHINE_Data.mat")
# 2026-12-03 에 받은 파일 기준. results/summary.json 이 이 파일로 만들어졌다.
EXPECTED_SIZE = 2_170_264
EXPECTED_SHA256 = "8d4e40f2c692c0a80a3e307665d31207037f52ed4bba89ecad60d8de86aa24c7"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if os.path.exists(DEST) and "--force" not in sys.argv:
        print(f"이미 있음: {DEST}")
    else:
        os.makedirs(os.path.dirname(DEST), exist_ok=True)
        print(f"다운로드: {URL}")
        urllib.request.urlretrieve(URL, DEST)
        print(f"저장: {DEST}")
    size, digest = os.path.getsize(DEST), sha256(DEST)
    print(f"크기 {size:,} bytes, sha256 {digest}")
    if size != EXPECTED_SIZE or digest != EXPECTED_SHA256:
        print("경고: 기록된 파일과 다릅니다. 원 페이지의 파일이 바뀌었을 수 있으니 "
              "results/summary.json 수치가 달라질 수 있습니다.")
        return 1
    print("확인: 기록된 파일과 같습니다.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
