"""OCR 封装：RapidOCR 懒加载，缺失时降级为不可用而非崩溃。

设计：``OcrEngine`` 是全项目唯一触碰 OCR 库的地方。核心算法层（core/）
不依赖 OCR —— CER 指标只接收「识别出的文本」字符串。

模型与参数（RapidOCR 1.4.4，本地 onnxruntime，断网可用）：

* 检测 PP-OCRv4 det（``limit_side_len=736``、``limit_type=min``）；
* 识别 PP-OCRv4 rec，方向分类 PP-LCNet（mobile v2.0）；
* 前端统一把长边缩到 ``max_side_len=2000``、短边抬到 736。

输入契约（RapidOCR ``LoadImage`` 的实际行为，四种输入实测结果一致）：

* 二维灰度/二值图 → 自动 ``GRAY2BGR``，可以直接传二值输出；
* 三通道 ndarray → **按 BGR 解释**，与全项目约定一致，不要传 RGB；
* float[0,1] → 由 ``to_uint8`` 先转 uint8，避免 0..1 被当成 0..255。

输出契约：

* 文本行按 ``sorted_boxes``（先 y 后 x）排序后以 ``\\n`` 连接，单栏文档的
  阅读顺序正确；多栏/表格会串行，不能直接用于版面分析；
* ``text_score=0.5`` 以下的检测框被丢弃 —— 漏行在 CER 里按删除计错，
  这正是「端到端识别率」应有的口径；
* 只返回文本、不返回置信度：CER 只需要文本，置信度是模型自评，不能替代 GT。

评测注意：前端的长边 2000 上限意味着 2480×3508 的 300 DPI 页面实际按
1414×2000 识别。采样实验里的 DPI 是「输入采样率」，不是 OCR 实际看到的
分辨率，报告里要把这一层写清。
"""

from __future__ import annotations

import logging

from docscan.core.types import Image, to_uint8

log = logging.getLogger("docscan.ocr")


class OcrEngine:
    """懒加载的 OCR 引擎包装。

    用法::

        engine = OcrEngine()
        if engine.available():
            text = engine.recognize(img)
    """

    def __init__(self) -> None:
        self._engine = None
        self._tried = False
        self._available = False

    def available(self) -> bool:
        """OCR 库是否可用。首次调用会尝试 import 并缓存结果。"""
        if not self._tried:
            self._tried = True
            try:
                import rapidocr_onnxruntime  # noqa: F401

                self._available = True
            except ImportError:
                self._available = False
                log.info("RapidOCR 未安装，OCR 相关功能降级（安装：uv pip install -e '.[ocr]'）")
        return self._available

    def recognize(self, img: Image) -> str | None:
        """识别图像文本。

        Args:
            img: BGR 图像（uint8 或 float）。

        Returns:
            识别出的全文（各文本行以换行连接）；不可用或失败时返回 None。
        """
        if not self.available():
            return None
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR()

        u8 = to_uint8(img)
        try:
            result, _elapsed = self._engine(u8)
        except Exception as exc:
            log.warning("OCR 识别失败：%s", exc)
            return None

        if not result:
            return ""
        return "\n".join(str(line[1]) for line in result)


_default_engine: OcrEngine | None = None


def get_engine() -> OcrEngine:
    """进程级共享引擎（懒加载 + 缓存 import 判断）。"""
    global _default_engine
    if _default_engine is None:
        _default_engine = OcrEngine()
    return _default_engine
