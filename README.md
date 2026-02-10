 (cd "$(git rev-parse --show-toplevel)" && git apply --3way <<'EOF' 
diff --git a/README.md b/README.md
new file mode 100644
index 0000000000000000000000000000000000000000..d04935009903bb81a4af5ec8d77681e6c8b45cbf
--- /dev/null
+++ b/README.md
@@ -0,0 +1,35 @@
+# JEM Dual Mask Part Color Transfer (ComfyUI Custom Node)
+
+`JEMDualMaskPartColorTransfer` 노드 설치/사용 안내입니다.
+
+## 어디서 받나요?
+이 저장소(브랜치) 자체가 노드 파일입니다.
+
+- `jem_dual_mask_part_color_transfer.py`
+- `__init__.py`
+
+ComfyUI에서는 보통 `custom_nodes` 폴더에 노드 폴더를 넣어 설치합니다.
+
+## 설치 방법
+
+### 방법 1) Git으로 설치 (권장)
+```bash
+cd /path/to/ComfyUI/custom_nodes
+git clone https://github.com/wndmsals123-source/workflow_comfy jem_dual_mask_part_color_transfer
+```
+
+### 방법 2) ZIP으로 설치
+1. 이 저장소를 ZIP으로 다운로드
+2. 압축 해제 후 폴더명을 `jem_dual_mask_part_color_transfer` 로 정리
+3. 폴더를 `ComfyUI/custom_nodes/` 아래로 이동
+
+## 적용
+1. ComfyUI 재시작
+2. 노드 검색에서 `JEM Dual Mask Part Color Transfer` 또는 `JEMDualMaskPartColorTransfer` 입력
+
+## 입력/출력
+- 입력: `source_image`, `ref_image`, `source_mask`, `ref_mask`, `resize_mode(center_pad)`, `method(lab_mvgd)`, `strength`, `blur_radius`, `feather`, `keep_luminance`, `sat_clamp`, `min_mask_area`, `auto_dilate_px`
+- 출력: `image`
+
+## 참고
+환경에 `torch`가 없으면 실행이 안 됩니다. ComfyUI 기본 환경(파이토치 포함)에서 사용하세요.
 
EOF
)
