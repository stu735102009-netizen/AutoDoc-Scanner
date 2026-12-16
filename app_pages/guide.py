"""In-app Vietnamese user manual, installation guide, and error troubleshooting page."""

from __future__ import annotations

import streamlit as st

st.caption("Hướng dẫn cài đặt, quy trình quét tài liệu tự động và cách xử lý các tình huống lỗi thường gặp.")

with st.container(border=True):
    st.subheader("1. Cài đặt & Yêu cầu hệ thống", icon=":material/menu_book:")
    st.markdown(
        """
- **Python**: Phiên bản 3.10 trở lên (đã kiểm thử tốt trên Python 3.14).
- **Thư viện Python**: `opencv-python`, `numpy`, `pillow`, `pillow-heif`, `pytesseract`, `reportlab`, `streamlit`, `pytest`.
- **Tesseract-OCR (bắt buộc cho tính năng OCR)**:
  - Trên Windows, cài đặt từ bản phân phối UB-Mannheim vào `C:\\Program Files\\Tesseract-OCR\\tesseract.exe`.
  - Khi cài đặt, nhớ chọn thêm gói ngôn ngữ **Vietnamese (`vie`)** và **English (`eng`)** trong mục *Additional language data*.
- **Khởi chạy ứng dụng**:
  ```powershell
  .\\.venv\\Scripts\\python.exe -m streamlit run streamlit_app.py
  ```
"""
    )

with st.container(border=True):
    st.subheader("2. Quy trình quét tài liệu 5 bước", icon=":material/document_scanner:")
    st.markdown(
        """
1. **Chọn nguồn ảnh**: Tải một hoặc nhiều ảnh (`JPG`, `PNG`, `BMP`, `TIFF`, `WebP`, `HEIC` từ iPhone), chụp trực tiếp qua webcam, hoặc dùng bộ **Ảnh mẫu kiểm thử** tích hợp sẵn.
2. **Phát hiện & căn chỉnh 4 góc**: Thuật toán đa chiến lược (CLAHE + Canny, Shadow-Normalized Otsu, LAB/HSV Fusion) tự động tìm 4 góc tờ giấy. Nếu ảnh bị chói hoặc nền trùng màu, bạn có thể kéo trực tiếp 4 điểm `TL, TR, BR, BL` trên khung ảnh.
3. **Chỉnh sửa hình ảnh**:
   - **Xoay & Căn thẳng**: Xoay nhanh ±90°, xoay tinh chỉnh hoặc bấm **Căn thẳng** để tự động bù nghiêng dòng chữ.
   - **Cắt viền**: Thu gọn 4 mép theo phần trăm để loại bỏ phần nền thừa.
   - **Chế độ quét & Ánh sáng**: Dùng **Quét tài liệu (Khử bóng)** cho ảnh chụp bị bóng tay/đèn, hoặc **Trắng đen sắc nét (OCR)** trước khi nhận diện chữ; tinh chỉnh thêm độ sáng, tương phản, độ sắc nét.
4. **Nhận diện nội dung (OCR)**: Chọn ngôn ngữ (`vie+eng`, `vie`, `eng`) và nhấn **Nhận diện nội dung (OCR)**. Bạn có thể kiểm tra độ tin cậy trung bình, bật khung từ OCR trên ảnh, chỉnh sửa văn bản trực tiếp và tải về tệp `.txt`.
5. **Chuyển đổi PDF & Lưu trữ**:
   - Với tài liệu nhiều trang, nhấn **Thêm vào bộ PDF** cho từng trang, đặt tên tài liệu, chọn khổ trang (`A4`, `Letter`, hoặc `Khớp kích thước ảnh`), bật **Searchable PDF** nếu muốn tìm kiếm/bôi đen chữ trong PDF.
   - Nhấn **Tạo & Lưu vào thư mục** để lưu đồng thời PDF + văn bản OCR vào thư mục cố định `scanned_documents/`.
"""
    )

with st.container(border=True):
    st.subheader("3. Mẹo để đạt độ chính xác cao", icon=":material/auto_fix_high:")
    st.markdown(
        """
- Đặt tài liệu phẳng trên mặt bàn có **màu tương phản** (ví dụ giấy trắng trên bàn gỗ tối màu hoặc tấm lót sẫm).
- Giữ đủ khoảng trống 4 mép ảnh để thuật toán nhìn thấy đủ 4 cạnh giấy.
- Nếu chụp trong phòng tối hoặc có bóng đổ chéo, chọn chế độ **Quét tài liệu (Khử bóng)** để tự động cân bằng nền sáng trước khi chạy OCR hoặc xuất PDF.
"""
    )

with st.container(border=True):
    st.subheader("4. Bảng xử lý lỗi thường gặp", icon=":material/warning:")
    st.markdown(
        """
| Mã lỗi | Nguyên nhân | Cách khắc phục |
|---|---|---|
| `UNSUPPORTED_IMAGE` | Tệp tải lên không đúng định dạng ảnh hỗ trợ | Chuyển đổi sang `JPG`, `PNG`, `BMP`, `TIFF`, `WebP` hoặc `HEIC`. |
| `CORRUPTED_IMAGE` | Ảnh rỗng (0 byte), bị hỏng header hoặc kích thước `< 32×32px` | Kiểm tra lại tệp nguồn hoặc chụp lại ảnh có độ phân giải rõ hơn. |
| `DOCUMENT_NOT_FOUND` | Không tìm thấy đủ 4 cạnh tài liệu do nền trùng màu, thiếu sáng hoặc giấy bị cắt mất góc | Ứng dụng tự đặt khung dự phòng; kéo chỉnh thủ công 4 góc `TL, TR, BR, BL` trên ảnh hoặc bấm **Chọn toàn ảnh**. |
| `INVALID_EDIT_PARAMS` | Thông số cắt vượt quá 95% hoặc vùng cắt quá nhỏ (`< 16×16px`) | Giảm tỷ lệ cắt viền hoặc mở rộng khoảng cách giữa 4 góc. |
| `OCR_ERROR` | Chưa cài Tesseract-OCR, sai đường dẫn `tesseract.exe` hoặc thiếu gói ngôn ngữ `vie.traineddata` | Vào trang **Kiểm thử & Chẩn đoán** để kiểm tra đường dẫn `tesseract.exe` và danh sách ngôn ngữ đã cài. |
| `PDF_EXPORT_ERROR` | Hàng đợi trang trống hoặc không đủ quyền ghi tệp | Thêm ít nhất 1 trang tài liệu và kiểm tra quyền ghi ổ đĩa. |
| `STORAGE_ERROR` | Không tạo hoặc ghi được vào thư mục `scanned_documents/` | Kiểm tra đường dẫn thư mục lưu trữ ở trang **Thư viện tài liệu**. |
"""
    )
