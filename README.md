# Ứng dụng Quét Tài Liệu Tự Động (AutoDoc Scanner)

Ứng dụng xử lý ảnh giúp tự động phát hiện ranh giới tài liệu từ ảnh chụp (máy ảnh, điện thoại, webcam), cắt phẳng phối cảnh, chỉnh sửa chất lượng, nhận diện nội dung văn bản (OCR tiếng Việt & tiếng Anh), xuất tệp PDF (một hoặc nhiều trang, hỗ trợ Searchable PDF) và lưu trữ tập trung trong thư mục cố định.

## Tính năng chính

1. **Tự động phát hiện & cắt phối cảnh tài liệu** (`scanner/detector.py`)
   - Kết hợp nhiều chiến lược xử lý ảnh: CLAHE + Bilateral + Auto-Canny, Shadow-Normalized Otsu, LAB/HSV Multi-Channel Fusion, Adaptive Thresholding.
   - Đánh giá độ tin cậy, kiểm tra hình học 4 góc và hỗ trợ **kéo chỉnh 4 góc thủ công** trực tiếp trên ảnh khi gặp điều kiện ánh sáng phức tạp.
2. **Chỉnh sửa hình ảnh** (`scanner/editor.py`)
   - Xoay ±90°, xoay tinh chỉnh, **tự động căn thẳng dòng chữ (Auto-Deskew)**.
   - Cắt viền theo tỷ lệ 4 mép.
   - Chỉnh độ sáng, tương phản, độ sắc nét và 5 chế độ quét (`Màu gốc`, `Tăng cường màu`, `Thang xám`, `Quét tài liệu (Khử bóng)`, `Trắng đen sắc nét (OCR)`).
3. **Nhận diện nội dung OCR** (`scanner/ocr_engine.py`)
   - Tích hợp Tesseract OCR hỗ trợ tiếng Việt (`vie`), tiếng Anh (`eng`) và song ngữ (`vie+eng`).
   - Tiền xử lý tăng nét, hiển thị độ tin cậy trung bình, khung vùng từ nhận diện và cho phép sửa/tải tệp `.txt`.
4. **Chuyển đổi sang PDF & Lưu trữ cố định** (`scanner/pdf_exporter.py`, `scanner/storage.py`)
   - Hỗ trợ xuất PDF đơn trang hoặc ghép nhiều trang (`A4`, `Letter`, `Khớp kích thước ảnh`), tùy chọn nhúng lớp văn bản tìm kiếm (**Searchable PDF**).
   - Lưu trữ tập trung trong thư mục cố định `scanned_documents/` (có tìm kiếm theo tên và nội dung OCR).
5. **Xử lý lỗi & Kiểm thử đa điều kiện** (`scanner/exceptions.py`, `tests/`)
   - Phân loại lỗi rõ ràng (`UNSUPPORTED_IMAGE`, `CORRUPTED_IMAGE`, `DOCUMENT_NOT_FOUND`, `OCR_ERROR`, `PDF_EXPORT_ERROR`, `STORAGE_ERROR`) kèm hướng khắc phục và nhật ký tại `logs/scanner.log`.
   - Bộ kiểm thử tự động `pytest` (unit test + Streamlit `AppTest` + 6 kịch bản mẫu ánh sáng khác nhau).

## Cài đặt nhanh

1. Tạo môi trường ảo và cài đặt thư viện:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
2. Cài đặt **Tesseract-OCR** (trên Windows mặc định ở `C:\Program Files\Tesseract-OCR\tesseract.exe`) kèm gói ngôn ngữ `vie` và `eng`.
3. Chạy ứng dụng:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
   ```
4. Chạy bộ kiểm thử:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v
   ```

Xem chi tiết tại [docs/HUONG_DAN_SU_DUNG.md](docs/HUONG_DAN_SU_DUNG.md).
