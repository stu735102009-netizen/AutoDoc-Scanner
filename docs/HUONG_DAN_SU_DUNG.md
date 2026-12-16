# Hướng dẫn sử dụng ứng dụng Quét Tài Liệu Tự Động

## 1. Yêu cầu hệ thống & Cài đặt

### 1.1. Phần mềm cần có
- **Python 3.10 trở lên** (khuyến nghị 3.11–3.14).
- **Tesseract-OCR**:
  - Tải bộ cài cho Windows từ UB-Mannheim Tesseract (`tesseract-ocr-w64-setup-*.exe`).
  - Trong bước **Choose Components**, mở mục *Additional language data* và tích chọn **Vietnamese (`vie`)** cùng **English (`eng`)**.
  - Đường dẫn cài đặt mặc định: `C:\Program Files\Tesseract-OCR\tesseract.exe` (ứng dụng sẽ tự động nhận diện đường dẫn này).

### 1.2. Cài đặt thư viện Python
Mở PowerShell tại thư mục dự án (`d:\XLA\ck`) và chạy:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 1.3. Khởi chạy ứng dụng
```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```
Sau khi chạy, mở trình duyệt tại địa chỉ hiển thị trên terminal (mặc định `http://localhost:8501`).

---

## 2. Hướng dẫn sử dụng chi tiết

Ứng dụng gồm 4 trang ở thanh điều hướng phía trên:

### Trang 1: Quét tài liệu
1. **Chọn nguồn ảnh đầu vào**:
   - **Tải ảnh lên**: Hỗ trợ chọn 1 hoặc nhiều ảnh từ máy tính hoặc điện thoại (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`, `.tif`, `.tiff`, `.heic`, `.heif`). Khi tải nhiều ảnh, bạn có thể bấm **Quét nhanh tất cả vào bộ PDF** để tự động cắt phẳng và gom toàn bộ vào danh sách trang.
   - **Chụp từ camera**: Chụp trực tiếp bằng webcam máy tính.
   - **Ảnh mẫu kiểm thử**: 6 ảnh mẫu tích hợp sẵn (rõ nét, nghiêng phối cảnh, bóng đổ, thiếu sáng, xoay 90°, ảnh trống báo lỗi) để trải nghiệm ngay.
2. **Phát hiện & căn chỉnh 4 góc**:
   - Hệ thống tự động tìm 4 góc giấy (`TL`, `TR`, `BR`, `BL`) và hiển thị khung màu xanh (hoặc màu vàng nếu độ tin cậy thấp).
   - Bạn có thể dùng chuột kéo trực tiếp 4 điểm góc trên khung ảnh để tinh chỉnh chính xác, hoặc bấm **Phát hiện lại** / **Chọn toàn ảnh**.
   - Chuyển chế độ **Biên Canny** hoặc **Khung phát hiện** để quan sát các bước xử lý ảnh.
3. **Chỉnh sửa hình ảnh**:
   - **Xoay & Căn thẳng**: Xoay trái/phải 90°, kéo thanh trượt xoay tinh chỉnh (`-20°` đến `+20°`), hoặc bấm **Căn thẳng** để tự động làm thẳng dòng chữ bị nghiêng.
   - **Cắt viền (%)**: Cắt gọn 4 mép trên/dưới/trái/phải nếu còn viền thừa.
   - **Chế độ quét & Ánh sáng**:
     - `Màu gốc`: Giữ nguyên màu sắc sau khi cắt phẳng.
     - `Tăng cường màu`: Cân bằng sáng cục bộ (CLAHE) và làm nét chữ màu/dấu đỏ.
     - `Thang xám`: Chuyển ảnh xám trung tính.
     - `Quét tài liệu (Khử bóng)`: Khử bóng đổ không đều trên giấy bằng phép chia nền hình thái học — phù hợp nhất cho ảnh chụp điện thoại bị bóng tay/bóng đèn.
     - `Trắng đen sắc nét (OCR)`: Nhị phân hóa thích nghi tạo nền trắng chữ đen rõ nét.
4. **Nhận diện văn bản (OCR)**:
   - Chọn ngôn ngữ (`vie+eng`, `vie`, `eng`) và bật **Tiền xử lý OCR**.
   - Nhấn **Nhận diện nội dung (OCR)** để xem số từ, độ tin cậy trung bình, khung bao từng từ trên ảnh và chỉnh sửa văn bản trong ô kết quả trước khi tải `.txt`.
5. **Chuyển đổi sang PDF & Lưu trữ**:
   - Nhấn **Thêm vào bộ PDF** để ghép nhiều trang thành 1 tài liệu PDF.
   - Đặt tên tài liệu, chọn khổ trang (`A4`, `Letter`, hoặc `Khớp kích thước ảnh`), mức nén JPEG và bật/tắt **Searchable PDF**.
   - Nhấn **Tạo PDF** để tải xuống ngay, hoặc **Tạo & Lưu vào thư mục** để lưu cố định vào `scanned_documents/`.

### Trang 2: Thư viện tài liệu
- Hiển thị tất cả tài liệu đã lưu trong thư mục cố định `scanned_documents/`.
- Hỗ trợ tìm kiếm tức thì theo tên tài liệu hoặc nội dung văn bản OCR bên trong, tải xuống PDF, xem lại văn bản OCR hoặc xóa tài liệu.

### Trang 3: Kiểm thử & Chẩn đoán
- Kiểm tra nhanh trạng thái Tesseract-OCR, danh sách ngôn ngữ đã cài và quyền ghi của thư mục lưu trữ.
- Cho phép chạy kiểm thử tự động trên 6 kịch bản ánh sáng/góc chụp khác nhau và xem bảng thống kê độ tin cậy, thời gian xử lý.
- Xem nhật ký lỗi gần nhất tại `logs/scanner.log`.

### Trang 4: Hướng dẫn sử dụng
- Tra cứu nhanh quy trình sử dụng và bảng mã lỗi ngay trong giao diện ứng dụng.

---

## 3. Xử lý lỗi & Khắc phục sự cố

| Mã lỗi | Tình huống xảy ra | Cách xử lý |
|---|---|---|
| `UNSUPPORTED_IMAGE` | Tải tệp không phải ảnh hoặc định dạng chưa hỗ trợ | Chuyển tệp sang JPG, PNG, BMP, TIFF, WebP hoặc HEIC. |
| `CORRUPTED_IMAGE` | Tệp 0 byte, ảnh bị hỏng cấu trúc hoặc nhỏ hơn `32×32px` | Kiểm tra lại tệp nguồn hoặc dùng ảnh có độ phân giải cao hơn. |
| `DOCUMENT_NOT_FOUND` | Không phát hiện được 4 cạnh tài liệu (nền quá giống màu giấy, quá tối, hoặc mất góc) | Kéo chỉnh 4 điểm góc `TL, TR, BR, BL` thủ công trên ảnh hoặc bấm **Chọn toàn ảnh**. |
| `INVALID_EDIT_PARAMS` | Tổng tỷ lệ cắt viền đối diện `>= 95%` hoặc vùng cắt `< 16×16px` | Bấm **Đặt lại chỉnh sửa** hoặc giảm thông số cắt. |
| `OCR_ERROR` | Chưa cài Tesseract-OCR, sai đường dẫn `tesseract.exe`, hoặc thiếu `vie.traineddata` | Mở trang **Kiểm thử & Chẩn đoán**, nhập đúng đường dẫn `tesseract.exe` và kiểm tra gói ngôn ngữ. |
| `PDF_EXPORT_ERROR` | Không có trang ảnh nào hoặc lỗi ghi tệp PDF | Đảm bảo có ít nhất 1 trang hợp lệ và còn dung lượng ổ đĩa. |
| `STORAGE_ERROR` | Không thể tạo/ghi thư mục `scanned_documents/` | Kiểm tra quyền ghi hoặc đổi sang thư mục khác ở trang **Thư viện tài liệu**. |
