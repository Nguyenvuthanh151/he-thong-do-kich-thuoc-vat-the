# Hệ thống đo kích thước vật thể

Đo **chiều dài và chiều rộng** của vật thể trong ảnh (đơn vị mm) bằng thị giác máy tính với OpenCV. Hệ thống tự tìm vật thể ở giữa khung hình, đo kích thước theo pixel rồi quy đổi ra mm nhờ một vật chuẩn có kích thước đã biết — **thẻ 90 × 55 mm** hoặc **mã ArUco 40 mm**.

Kèm theo là ứng dụng Streamlit để tiền xử lý ảnh tương tác (blur, ngưỡng, morphology, Canny → mask) và so sánh định lượng giữa các cách tạo mask trước khi đo.

![Ảnh mẫu](images/test_image2.jpg)

## Tính năng

- Tự động phát hiện vật thể trung tâm bằng Canny + contour + morphology.
- Đo kích thước bằng phân tích thành phần chính (PCA) trên contour — không phụ thuộc hướng đặt vật thể.
- Tự quy đổi tỷ lệ px/mm theo thứ tự ưu tiên: **thẻ 90 × 55 mm** → **ArUco 4x4_50 (40 mm)** → mặc định 1 px = 1 mm (có cảnh báo).
- Xuất ảnh kết quả có chú thích kích thước, ảnh cắt vật thể và ảnh vùng mốc tỷ lệ.
- Tiền xử lý tương tác trên web: Gaussian blur, Otsu/ngưỡng tay, morphology, mask từ Canny, so sánh IoU / Dice / số thành phần liên thông.
- Script phụ trợ: tạo và kiểm tra mã ArUco, chuẩn hóa kích thước ảnh.

## Cấu trúc dự án

```
he-thong-do-kich-thuoc-vat-the/
├── main.py                  # Đo kích thước vật thể (pipeline chính)
├── TienXuLy.py              # Ứng dụng Streamlit tiền xử lý ảnh
├── gen-marker.py            # Sinh mã ArUco 4x4_50 (ID 0, 500×500 px)
├── detect-maker.py          # Kiểm tra phát hiện ArUco trên một ảnh
├── Crop.py                  # Cắt ảnh 720×845 từ ảnh rộng 720 px
├── resize.py                # Resize hàng loạt về 720×960, đổi tên img_XX.jpg
├── requirements.txt         # Thư viện cần cài
├── "ArUco marker 50x50.docx"# Mẫu marker để in
├── images/                  # Toàn bộ ảnh mẫu và ảnh minh họa
│   ├── img_70.jpg           # Ảnh có vật chuẩn
│   ├── img_700.jpg          # Ảnh có vật chuẩn
│   ├── test_image.png
│   ├── test_image2.jpg      # Ảnh minh họa ở đầu README
│   └── test_image3.jpg
└── README.en.md             # Bản README tiếng Anh
```

## Cài đặt

Yêu cầu Python 3.9+ và OpenCV ≥ 4.7 (module `cv2.aruco` đã nằm trong gói chính).

```bash
pip install -r requirements.txt
```

Nếu dùng bản OpenCV cũ hơn, cài `opencv-contrib-python` để có ArUco.

## Quy trình sử dụng

1. **Tạo vật chuẩn** — chạy `python gen-marker.py` để sinh `aruco_marker_id0.png`, in với kích thước cạnh 40 mm (hoặc dùng thẻ nhựa 90 × 55 mm).
2. **Chuẩn bị ảnh** — đưa ảnh về kích thước chuẩn bằng `Crop.py` (cắt 720 × 845) hoặc `resize.py` (720 × 960). Có thể bỏ qua nếu ảnh đã đúng yêu cầu.
3. **Tiền xử lý (tuỳ chọn)** — `streamlit run TienXuLy.py`, đặt ảnh trong thư mục `data/`, chỉnh tham số ở sidebar rồi bấm **XỬ LÝ ẢNH**. Kết quả (Canny, binary, mask) ghi vào `output/`.
4. **Đo kích thước** — đặt ảnh cần đo cùng thư mục với `main.py` rồi chạy `python main.py`. Kết quả in ra console và lưu trong `result/`:
   - `*_result.jpg`: ảnh gốc có vẽ contour và nhãn `L: … mm, W: … mm`
   - `*_center.jpg`: ảnh cắt vật thể trung tâm
   - `*_scale.jpg`: ảnh cắt vùng mốc tỷ lệ (thẻ hoặc ArUco)
5. **Kiểm tra nhanh** — `python detect-maker.py` để xem marker có được nhận đúng trên ảnh mẫu hay không.

## Các script

| Script | Đầu vào | Đầu ra / Chức năng |
|---|---|---|
| `main.py` | Ảnh `.jpg/.jpeg/.png` trong thư mục hiện tại | Đo vật thể trung tâm, lưu 3 loại ảnh vào `result/` |
| `TienXuLy.py` | Ảnh trong `data/` | App Streamlit: 6 bước xử lý, mask, metrics so sánh |
| `gen-marker.py` | — | `aruco_marker_id0.png` (500 × 500 px) |
| `detect-maker.py` | `img_7000.jpg` | Cửa sổ hiển thị marker được phát hiện + danh sách ID |
| `Crop.py` | Ảnh trong `720x960/` | Ảnh 720 × 845 trong `images_cropped/` |
| `resize.py` | Ảnh trong thư mục `INPUT_DIR` | Ảnh 720 × 960 đổi tên `img_01.jpg`… trong `OUTPUT_DIR` |

> `resize.py` đang hard-code đường dẫn Windows (`C:\Users\HAT\Desktop\...`), cần sửa `INPUT_DIR` / `OUTPUT_DIR` trước khi chạy.

## Nguyên lý đo

1. **Tìm mốc tỷ lệ**: dò thẻ 90 × 55 mm bằng adaptive threshold + Canny + xấp xỉ đa giác 4 cạnh (kiểm tra tỷ lệ 1.636); nếu không thấy thì dò ArUco 4x4_50 và dùng cạnh 40 mm. Từ kích thước pixel suy ra `ppm` (pixel per mm).
2. **Tiền xử lý ảnh đo**: grayscale → Gaussian blur → ngưỡng nhị phân → Canny tự động (sigma 0.33) → morphology close.
3. **Tìm vật thể**: lấy các contour có diện tích ≥ 1000 px², chọn contour gần tâm ảnh nhất.
4. **Đo**: làm mịn contour bằng `approxPolyDP`, chiếu các điểm lên 2 trục chính (PCA) để lấy chiều dài/chiều rộng theo pixel, chia cho `ppm` để ra mm.
5. **Hiển thị**: vẽ contour đỏ, tô xanh vùng mốc tỷ lệ, ghi kích thước lên ảnh kết quả.

## Thành viên

- Hồ An Triệu
- Lại Đỗ Minh Quân
- Nguyễn Vũ Thành

## Lưu ý

- Ảnh càng vuông góc với mặt phẳng vật thể và mốc tỷ lệ thì sai số càng nhỏ; vật chuẩn nên nằm cùng độ sâu với vật cần đo.
- Nếu không tìm thấy thẻ/ArUco, chương trình dùng `ppm = 1.0` nên kết quả chỉ mang tính tương đối.
- Các script ghi kết quả vào thư mục con của thư mục hiện tại, cần quyền ghi.
- Ảnh mẫu nằm trong `images/`. `main.py` chỉ quét ảnh ở thư mục hiện tại, nên muốn đo ảnh mẫu thì copy ảnh ra thư mục gốc rồi chạy `python main.py` (hoặc đổi `input_dir` trong `main()`).

## Giấy phép

Dự án phục vụ mục đích học tập/môn Xử lý ảnh số.
