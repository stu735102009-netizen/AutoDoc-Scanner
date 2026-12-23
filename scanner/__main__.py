"""Module entrypoint enabling `python -m scanner` for both CLI pipeline and Streamlit UI."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from scanner.detector import detect_document_corners, four_point_transform
from scanner.editor import SCAN_MODE_LABELS, EditConfig, ScanMode, apply_edit_pipeline
from scanner.exceptions import DocumentScanError
from scanner.image_io import encode_image_bytes, load_image_from_bytes, load_image_from_path
from scanner.ocr_engine import run_ocr
from scanner.pdf_exporter import PageSizeMode, export_images_to_pdf
from scanner.samples import generate_sample_cases
from scanner.storage import save_scanned_document
from scanner.translator import TARGET_LANGUAGES, translate_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _cmd_ui(port: int) -> int:
    app_file = PROJECT_ROOT / "streamlit_app.py"
    if not app_file.is_file():
        print(f"Không tìm thấy {app_file}", file=sys.stderr)
        return 1
    cmd = [sys.executable, "-m", "streamlit", "run", str(app_file), "--server.port", str(port)]
    return subprocess.call(cmd, cwd=str(PROJECT_ROOT))


def _cmd_scan(args: argparse.Namespace) -> int:
    try:
        loaded = load_image_from_path(args.image)
        det = detect_document_corners(loaded.bgr, return_debug=False, use_deep_learning=not args.no_dl)
        print(f"[Phát hiện góc] found={det.found} | {det.strategy} | conf={det.confidence:.2f}")
        warped = four_point_transform(loaded.bgr, det.corners)
        edited = apply_edit_pipeline(warped, EditConfig(scan_mode=args.mode))

        if args.out_image:
            Path(args.out_image).write_bytes(encode_image_bytes(edited, Path(args.out_image).suffix or ".png"))
            print(f"[Ảnh đã xử lý] Đã lưu: {args.out_image}")

        ocr_res = None
        if args.ocr or args.translate or args.save:
            ocr_res = run_ocr(
                edited,
                lang=args.lang,
                enhance=True,
                auto_orient=True,
                ocr_mode=args.ocr_mode,
                draw_boxes=False,
            )
            print(f"[OCR] {ocr_res.engine_detail} | {ocr_res.word_count} từ | Tin cậy TB: {ocr_res.mean_confidence:.1f}%")
            if ocr_res.text:
                print("--- Văn bản OCR ---")
                print(ocr_res.text)

        if args.translate and ocr_res and ocr_res.text.strip():
            tr = translate_text(ocr_res.text, source_lang=args.source_lang, target_lang=args.translate)
            print(f"\n--- Bản dịch ({TARGET_LANGUAGES[args.translate]} • {tr.backend_used}) ---")
            print(tr.translated_text)

        if args.pdf or args.save:
            report = export_images_to_pdf(
                [edited],
                page_size=args.page_size,
                title=args.title or Path(args.image).stem,
                ocr_results=[ocr_res] if ocr_res is not None else None,
                output_path=args.pdf,
            )
            if args.pdf:
                print(f"[PDF] Đã xuất: {args.pdf} ({report.size_bytes / 1024.0:.1f} KB)")
            if args.save:
                saved = save_scanned_document(
                    title=args.title or Path(args.image).stem,
                    pdf_bytes=report.pdf_bytes,
                    pages_bgr=[edited],
                    ocr_text=ocr_res.text if ocr_res else "",
                    ocr_language=args.lang if ocr_res else "",
                    searchable_pdf=report.searchable,
                )
                print(f"[Lưu trữ] Đã lưu vào: {saved.pdf_path}")
        return 0
    except DocumentScanError as err:
        print(err.to_report().format_text(), file=sys.stderr)
        return 2


def _cmd_translate(args: argparse.Namespace) -> int:
    try:
        text = Path(args.file).read_text(encoding="utf-8") if args.file else (args.text or "")
        res = translate_text(text, source_lang=args.source_lang, target_lang=args.target)
        print(res.translated_text)
        return 0
    except DocumentScanError as err:
        print(err.to_report().format_text(), file=sys.stderr)
        return 2


def _cmd_benchmark() -> int:
    samples = generate_sample_cases()
    ok_count = 0
    for sample in samples:
        t0 = time.perf_counter()
        loaded = load_image_from_bytes(sample.image_bytes, sample.filename)
        det = detect_document_corners(loaded.bgr, return_debug=False)
        ms = (time.perf_counter() - t0) * 1000.0
        passed = det.found == sample.expect_detected
        if passed:
            ok_count += 1
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {sample.filename:28s} | {det.strategy:28s} | conf={det.confidence:.2f} | {ms:6.1f} ms")
    print(f"Tổng kết: {ok_count}/{len(samples)} kịch bản đạt.")
    return 0 if ok_count == len(samples) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scanner",
        description="AutoDoc Scanner — Chạy giao diện web hoặc pipeline quét tài liệu, OCR, dịch thuật và xuất PDF theo module.",
    )
    sub = parser.add_subparsers(dest="command")

    p_ui = sub.add_parser("ui", help="Khởi chạy giao diện Streamlit (mặc định nếu không truyền lệnh con)")
    p_ui.add_argument("--port", type=int, default=8501, help="Cổng chạy Streamlit (mặc định: 8501)")

    p_scan = sub.add_parser("scan", help="Quét một ảnh tài liệu từ dòng lệnh")
    p_scan.add_argument("image", help="Đường dẫn ảnh đầu vào")
    p_scan.add_argument("--mode", choices=list(SCAN_MODE_LABELS.keys()), default="enhance_color")
    p_scan.add_argument("--lang", default="vie+eng", help="Ngôn ngữ Tesseract OCR (mặc định: vie+eng)")
    p_scan.add_argument(
        "--ocr-mode",
        choices=["standard", "handwriting", "math"],
        default="standard",
        help="Chế độ OCR: standard (văn bản in), handwriting (chữ viết tay), math (công thức toán LaTeX)",
    )
    p_scan.add_argument("--ocr", action="store_true", help="Chạy nhận diện văn bản OCR")
    p_scan.add_argument("--translate", choices=list(TARGET_LANGUAGES.keys()), default=None, help="Dịch văn bản OCR sang ngôn ngữ đích")
    p_scan.add_argument("--source-lang", default="auto", help="Ngôn ngữ nguồn khi dịch (mặc định: auto)")
    p_scan.add_argument("--pdf", default=None, help="Đường dẫn tệp PDF đầu ra")
    p_scan.add_argument("--out-image", default=None, help="Đường dẫn lưu ảnh đã cắt & lọc")
    p_scan.add_argument("--page-size", choices=["A4", "Letter", "fit"], default="A4")
    p_scan.add_argument("--title", default=None, help="Tiêu đề tài liệu")
    p_scan.add_argument("--save", action="store_true", help="Lưu vào thư mục scanned_documents/")
    p_scan.add_argument("--no-dl", action="store_true", help="Chỉ dùng OpenCV (tắt DocAligner ONNX)")

    p_tr = sub.add_parser("translate", help="Dịch nhanh văn bản hoặc tệp .txt")
    p_tr.add_argument("--text", default=None, help="Đoạn văn bản cần dịch")
    p_tr.add_argument("--file", default=None, help="Đường dẫn tệp .txt cần dịch")
    p_tr.add_argument("--source-lang", default="auto")
    p_tr.add_argument("--target", choices=list(TARGET_LANGUAGES.keys()), default="en")

    sub.add_parser("benchmark", help="Kiểm thử phát hiện góc trên 6 kịch bản mẫu")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cmd = args.command or "ui"
    if cmd == "ui":
        return _cmd_ui(getattr(args, "port", 8501))
    if cmd == "scan":
        return _cmd_scan(args)
    if cmd == "translate":
        return _cmd_translate(args)
    if cmd == "benchmark":
        return _cmd_benchmark()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
